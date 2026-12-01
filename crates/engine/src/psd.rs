//! Adobe Photoshop `.psd` import for Import to Stage, backed by `craft-psd`.

use crate::{EngineError, Result, Session};
use anicraft_doc::{Bitmap, BitmapId, ElementKind, Paint, Shape};
use anicraft_geom::{Affine, FillRule, Path};
use anicraft_svg::ImportedElement;
use craft_psd::{GrayImage, LayerNode, PsdFile, RgbaImage, SectionType};
use std::sync::Arc;

/// Maximum group nesting depth traversed when importing a PSD.
const MAX_GROUP_DEPTH: usize = 32;

/// One imported PSD layer in paint order (bottom first).
pub(crate) struct PsdLayer {
    pub name: String,
    pub visible: bool,
    pub element: ImportedElement,
}

/// Decoded PSD document ready to be placed onto the stage.
pub(crate) struct PsdImport {
    pub width: f32,
    pub height: f32,
    pub layers: Vec<PsdLayer>,
    pub last_bitmap: Option<u64>,
    pub skipped: usize,
}

impl PsdImport {
    pub fn report_summary(&self) -> String {
        if self.skipped == 0 {
            String::new()
        } else if self.skipped == 1 {
            "1 layer could not be imported.".to_string()
        } else {
            format!("{} layers could not be imported.", self.skipped)
        }
    }
}

/// Decodes a `.psd` file into bitmaps and positioned bitmap-filled shapes, one layer per PSD
/// raster layer (or one layer from the merged composite if the file has no layer records).
pub(crate) fn import(s: &mut Session, path: &std::path::Path, bytes: &[u8]) -> Result<PsdImport> {
    let psd = PsdFile::from_bytes(bytes).map_err(|e| EngineError::Format(format!("{}: {e}", path.display())))?;
    let (doc_w, doc_h) = (psd.header.width, psd.header.height);
    if doc_w == 0 || doc_h == 0 {
        return Err(EngineError::State(format!("{} has an empty canvas", path.display())));
    }

    let mut collector = Collector { s, bitmaps: Vec::new(), layers: Vec::new(), visited_non_empty: 0, skipped: 0 };

    if psd.layers().is_empty() {
        let img = psd.composite_rgba8().map_err(|e| EngineError::Format(format!("{}: {e}", path.display())))?;
        let name: String = path.file_stem().map_or_else(|| "Background".into(), |n| n.to_string_lossy().chars().take(128).collect());
        if let Some((bmp, layer)) = build_layer(collector.s, name, true, 1.0, img) {
            collector.bitmaps.push(bmp);
            collector.layers.push(layer);
        } else {
            collector.skipped += 1;
        }
    } else {
        let total_non_empty = psd
            .layers()
            .iter()
            .filter(|rec| {
                !matches!(
                    rec.section_type(),
                    SectionType::BoundingDivider | SectionType::OpenFolder | SectionType::ClosedFolder
                ) && rec.rect.width() > 0
                    && rec.rect.height() > 0
            })
            .count();
        let tree = psd.layer_tree_max_depth(MAX_GROUP_DEPTH);
        collector.visit(&psd, &tree, true, 1.0);
        collector.skipped += total_non_empty.saturating_sub(collector.visited_non_empty);
    }

    if collector.layers.is_empty() {
        return Err(EngineError::State(format!("{} has no layers AniCraft can import.", path.display())));
    }

    let last_bitmap = collector.bitmaps.last().map(|b| b.id.0);
    collector.s.doc.bitmaps.extend(collector.bitmaps);
    Ok(PsdImport {
        width: doc_w as f32,
        height: doc_h as f32,
        layers: collector.layers,
        last_bitmap,
        skipped: collector.skipped,
    })
}

struct Collector<'a> {
    s: &'a mut Session,
    bitmaps: Vec<Arc<Bitmap>>,
    layers: Vec<PsdLayer>,
    visited_non_empty: usize,
    skipped: usize,
}

impl Collector<'_> {
    fn visit(&mut self, psd: &PsdFile, nodes: &[LayerNode], parent_visible: bool, parent_alpha: f32) {
        for node in nodes {
            match node {
                LayerNode::Group { index, children, .. } => {
                    let (vis, alpha) = match psd.layers().get(*index) {
                        Some(rec) => (parent_visible && rec.is_visible(), parent_alpha * (f32::from(rec.opacity) / 255.0)),
                        None => (parent_visible, parent_alpha),
                    };
                    self.visit(psd, children, vis, alpha);
                }
                LayerNode::Layer { index } => {
                    let Some(layer) = psd.layer(*index) else {
                        continue;
                    };
                    let (rw, rh) = (layer.record.rect.width(), layer.record.rect.height());
                    if rw == 0 || rh == 0 {
                        continue;
                    }
                    self.visited_non_empty += 1;
                    let Ok(mut img) = layer.rgba8() else {
                        self.skipped += 1;
                        continue;
                    };
                    if let Some(Ok(mask)) = layer.user_mask() {
                        apply_user_mask(&mut img, &mask);
                    }
                    let raw_name = layer.name();
                    let name: String = if raw_name.trim().is_empty() {
                        format!("Layer {}", index + 1)
                    } else {
                        raw_name.chars().take(128).collect()
                    };
                    let visible = parent_visible && layer.record.is_visible();
                    let alpha = (parent_alpha * (f32::from(layer.record.opacity) / 255.0)).clamp(0.0, 1.0);
                    if let Some((bmp, psd_layer)) = build_layer(self.s, name, visible, alpha, img) {
                        self.bitmaps.push(bmp);
                        self.layers.push(psd_layer);
                    } else {
                        self.skipped += 1;
                    }
                }
            }
        }
    }
}

fn build_layer(s: &mut Session, name: String, visible: bool, alpha: f32, img: RgbaImage) -> Option<(Arc<Bitmap>, PsdLayer)> {
    let id = BitmapId(s.doc.alloc_id());
    let (w, h) = (img.width, img.height);
    let (left, top) = (img.left, img.top);
    let bitmap = Bitmap::from_rgba(id, name.clone(), w, h, img.data)?;
    let shape = Shape {
        path: Arc::new(Path::rect(0.0, 0.0, w as f32, h as f32)),
        fill: Some(Paint::Bitmap { bitmap: id, repeat: false, matrix: Affine::IDENTITY }),
        stroke: None,
        fill_rule: FillRule::NonZero,
        merge: false,
        warp: None,
    };
    let element = ImportedElement {
        name: name.clone(),
        transform: Affine::translate(left as f32, top as f32),
        alpha,
        kind: ElementKind::Shape(shape),
    };
    Some((Arc::new(bitmap), PsdLayer { name, visible, element }))
}

fn apply_user_mask(img: &mut RgbaImage, mask: &GrayImage) {
    let (iw, ih) = (img.width as usize, img.height as usize);
    let (m_left, m_top) = (i64::from(mask.left), i64::from(mask.top));
    let (m_right, m_bottom) = (m_left + i64::from(mask.width), m_top + i64::from(mask.height));
    let mw = mask.width as usize;

    for ly in 0..ih {
        let doc_y = i64::from(img.top) + ly as i64;
        for lx in 0..iw {
            let doc_x = i64::from(img.left) + lx as i64;
            let m = if doc_x >= m_left && doc_x < m_right && doc_y >= m_top && doc_y < m_bottom {
                let mx = (doc_x - m_left) as usize;
                let my = (doc_y - m_top) as usize;
                mask.data.get(my * mw + mx).copied().unwrap_or(mask.default_value)
            } else {
                mask.default_value
            };
            let idx = (ly * iw + lx) * 4 + 3;
            if let Some(a) = img.data.get_mut(idx) {
                *a = ((u16::from(*a) * u16::from(m) + 127) / 255) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::Session;
    use anicraft_doc::LayerKind;
    use craft_psd::{GroupSpec, LayerSpec, PixelData, PsdBuilder};
    use serde_json::json;

    #[test]
    fn import_to_stage_reads_multilayer_psd_with_names_positions_and_visibility() {
        let mut b = PsdBuilder::new(20, 10);
        let mut bg = LayerSpec::new("Backdrop", 0, 0, 4, 2, PixelData::Rgba8([255, 0, 0, 255].repeat(8)));
        bg.visible = false;
        b.push_layer(bg);
        let mut fg = LayerSpec::new("Hero", 6, 3, 2, 2, PixelData::Rgba8([0, 255, 0, 255].repeat(4)));
        fg.opacity = 128;
        b.push_layer(fg);
        b.composite(PixelData::Rgba8([0, 0, 0, 0].repeat(200)));
        let bytes = b.to_bytes().unwrap_or_default();
        assert!(!bytes.is_empty());

        let path = std::env::temp_dir().join(format!("anicraft-psd-test-{}.psd", std::process::id()));
        let wrote = std::fs::write(&path, &bytes);
        assert!(wrote.is_ok());

        let mut s = Session::new(anicraft_doc::Document::default());
        let res = s.execute("file.import", &json!({"path": path.display().to_string()}));
        let _ = std::fs::remove_file(&path);

        assert!(res.is_ok());
        if let Ok(v) = res {
            assert_eq!(v["elements"], 2);
            assert_eq!(v["layers"], 3);
            assert_eq!(v["width"], 20.0);
            assert_eq!(v["height"], 10.0);
            assert_eq!(s.doc.bitmaps.len(), 2);

            let tl = s.timeline();
            let folder = tl.layers.iter().find(|l| l.kind == LayerKind::Folder);
            assert!(folder.is_some());
            let names: Vec<(&str, bool)> = tl.layers.iter().filter(|l| l.kind == LayerKind::Normal && l.parent == folder.map(|f| f.id)).map(|l| (l.name.as_str(), l.visible)).collect();
            assert_eq!(names, [("Hero", true), ("Backdrop", false)]);
        }
    }

    #[test]
    fn import_to_stage_reads_flattened_psd_via_composite() {
        let mut b = PsdBuilder::new(4, 3);
        b.composite(PixelData::Rgba8([10, 20, 30, 255].repeat(12)));
        let bytes = b.to_bytes().unwrap_or_default();

        let path = std::env::temp_dir().join(format!("anicraft-psd-flat-{}.psd", std::process::id()));
        let wrote = std::fs::write(&path, &bytes);
        assert!(wrote.is_ok());

        let mut s = Session::new(anicraft_doc::Document::default());
        let res = s.execute("file.import", &json!({"path": path.display().to_string()}));
        let _ = std::fs::remove_file(&path);

        assert!(res.is_ok());
        if let Ok(v) = res {
            assert_eq!(v["elements"], 1);
            assert_eq!(v["layers"], 1);
            assert_eq!(s.doc.bitmaps.len(), 1);
        }
    }

    #[test]
    fn import_to_stage_reports_layers_beyond_max_group_depth() {
        let mut b = PsdBuilder::new(8, 8);
        b.push_layer(LayerSpec::new("Shallow", 0, 0, 2, 2, PixelData::Rgba8([255, 0, 0, 255].repeat(4))));
        for i in 0..=super::MAX_GROUP_DEPTH {
            b.begin_group(GroupSpec::new(format!("G{i}")));
        }
        b.push_layer(LayerSpec::new("TooDeep", 0, 0, 2, 2, PixelData::Rgba8([0, 0, 255, 255].repeat(4))));
        for _ in 0..=super::MAX_GROUP_DEPTH {
            assert!(b.end_group().is_ok());
        }
        b.composite(PixelData::Rgba8([0, 0, 0, 0].repeat(64)));
        let bytes = b.to_bytes().unwrap_or_default();
        assert!(!bytes.is_empty());

        let path = std::env::temp_dir().join(format!("anicraft-psd-deep-{}.psd", std::process::id()));
        let wrote = std::fs::write(&path, &bytes);
        assert!(wrote.is_ok());

        let mut s = Session::new(anicraft_doc::Document::default());
        let res = s.execute("file.import", &json!({"path": path.display().to_string()}));
        let _ = std::fs::remove_file(&path);

        assert!(res.is_ok());
        if let Ok(v) = res {
            assert_eq!(v["elements"], 1);
            assert_eq!(v["skipped"]["layer"], 1);
            assert_eq!(v["report"], "1 layer could not be imported.");
        }
    }
}

