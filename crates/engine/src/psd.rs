//! Adobe Photoshop `.psd` import for Import to Stage, backed by `craft-psd`.

use crate::{EngineError, Result, Session};
use anicraft_doc::{Bitmap, BitmapId, ElementKind, Paint, Shape};
use anicraft_geom::{Affine, FillRule, Path};
use anicraft_svg::ImportedElement;
use craft_psd::layer::{CHANNEL_REAL_USER_MASK, CHANNEL_USER_MASK};
use craft_psd::{GrayImage, LayerNode, LayerRecord, PsdFile, RgbaImage, SectionType};
use std::sync::Arc;

/// Maximum group nesting depth traversed when importing a PSD.
const MAX_GROUP_DEPTH: usize = 32;

/// Maximum total decoded RGBA pixel bytes admitted per PSD import (512 MiB).
pub(crate) const MAX_DECODED_PSD_BYTES: u64 = 512 * 1024 * 1024;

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
    import_with_budget(s, path, bytes, MAX_DECODED_PSD_BYTES)
}

fn import_with_budget(s: &mut Session, path: &std::path::Path, bytes: &[u8], budget_bytes: u64) -> Result<PsdImport> {
    let psd = PsdFile::from_bytes(bytes).map_err(|e| EngineError::Format(format!("{}: {e}", path.display())))?;
    let (doc_w, doc_h) = (psd.header.width, psd.header.height);
    if doc_w == 0 || doc_h == 0 {
        return Err(EngineError::State(format!("{} has an empty canvas", path.display())));
    }

    let mut collector = Collector {
        s,
        path,
        bitmaps: Vec::new(),
        layers: Vec::new(),
        visited_non_empty: 0,
        skipped: 0,
        decoded_bytes: 0,
        budget_bytes,
    };

    if psd.layers().is_empty() {
        collector.admit_pixels(u64::from(doc_w), u64::from(doc_h))?;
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
        collector.visit(&psd, &tree, true, 1.0)?;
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

fn layer_rgba_bytes(width: u64, height: u64) -> Option<u64> {
    width.checked_mul(height)?.checked_mul(4)
}

/// Peak decoded byte size held simultaneously by `Layer::user_mask`: the native channel plane at
/// `depth` (`ceil(w/8) * h` for 1-bit; `w * h * bytes_per_sample` for 8/16/32-bit) plus the
/// converted 8-bit `GrayImage` buffer (`w * h`).
fn user_mask_bytes(record: &LayerRecord, depth: u16) -> Option<std::result::Result<u64, ()>> {
    let id = if record.channel(CHANNEL_REAL_USER_MASK).is_some() {
        CHANNEL_REAL_USER_MASK
    } else if record.channel(CHANNEL_USER_MASK).is_some() {
        CHANNEL_USER_MASK
    } else {
        return None;
    };
    let rect = record.channel_rect(id);
    let (mw, mh) = (rect.width(), rect.height());
    if mw <= 0 || mh <= 0 {
        return Some(Ok(0));
    }
    let (w, h) = (mw as u64, mh as u64);
    let Some(gray_bytes) = w.checked_mul(h) else {
        return Some(Err(()));
    };
    let native_bytes = match depth {
        1 => w.div_ceil(8).checked_mul(h),
        8 => Some(gray_bytes),
        16 => gray_bytes.checked_mul(2),
        32 => gray_bytes.checked_mul(4),
        _ => None,
    };
    let Some(native_bytes) = native_bytes else {
        return Some(Err(()));
    };
    Some(native_bytes.checked_add(gray_bytes).ok_or(()))
}

struct Collector<'a> {
    s: &'a mut Session,
    path: &'a std::path::Path,
    bitmaps: Vec<Arc<Bitmap>>,
    layers: Vec<PsdLayer>,
    visited_non_empty: usize,
    skipped: usize,
    decoded_bytes: u64,
    budget_bytes: u64,
}

impl Collector<'_> {
    fn admit_bytes(&mut self, bytes: u64) -> Result<()> {
        let next_total = self.decoded_bytes.checked_add(bytes).ok_or_else(|| self.budget_error())?;
        if next_total > self.budget_bytes {
            return Err(self.budget_error());
        }
        self.decoded_bytes = next_total;
        Ok(())
    }

    fn admit_pixels(&mut self, width: u64, height: u64) -> Result<()> {
        let layer_bytes = layer_rgba_bytes(width, height).ok_or_else(|| self.budget_error())?;
        self.admit_bytes(layer_bytes)
    }

    fn admit_user_mask(&mut self, record: &LayerRecord, depth: u16) -> Result<bool> {
        let Some(res) = user_mask_bytes(record, depth) else {
            return Ok(false);
        };
        let mask_bytes = res.map_err(|()| self.budget_error())?;
        self.admit_bytes(mask_bytes)?;
        Ok(true)
    }

    fn budget_error(&self) -> EngineError {
        let mib = self.budget_bytes / (1024 * 1024);
        if mib > 0 {
            EngineError::Format(format!("{} exceeds the {mib} MiB decoded pixel budget for PSD import", self.path.display()))
        } else {
            EngineError::Format(format!("{} exceeds the {} byte decoded pixel budget for PSD import", self.path.display(), self.budget_bytes))
        }
    }

    fn visit(&mut self, psd: &PsdFile, nodes: &[LayerNode], parent_visible: bool, parent_alpha: f32) -> Result<()> {
        for node in nodes {
            match node {
                LayerNode::Group { index, children, .. } => {
                    let (vis, alpha) = match psd.layers().get(*index) {
                        Some(rec) => (parent_visible && rec.is_visible(), parent_alpha * (f32::from(rec.opacity) / 255.0)),
                        None => (parent_visible, parent_alpha),
                    };
                    self.visit(psd, children, vis, alpha)?;
                }
                LayerNode::Layer { index } => {
                    let Some(layer) = psd.layer(*index) else {
                        continue;
                    };
                    let (rw, rh) = (layer.record.rect.width(), layer.record.rect.height());
                    if rw <= 0 || rh <= 0 {
                        continue;
                    }
                    self.admit_pixels(rw as u64, rh as u64)?;
                    let has_mask = self.admit_user_mask(layer.record, psd.header.depth)?;
                    self.visited_non_empty += 1;
                    let Ok(mut img) = layer.rgba8() else {
                        self.skipped += 1;
                        continue;
                    };
                    if has_mask && let Some(Ok(mask)) = layer.user_mask() {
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
        Ok(())
    }
}

fn build_layer(s: &mut Session, name: String, visible: bool, alpha: f32, img: RgbaImage) -> Option<(Arc<Bitmap>, PsdLayer)> {
    let id = BitmapId(s.doc.alloc_id());
    let (w, h) = (img.width, img.height);
    let (left, top) = (img.left, img.top);
    let bitmap = Bitmap::from_rgba_stored(id, name.clone(), w, h, &img.data)?;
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
    use craft_psd::{GroupSpec, LayerSpec, MaskData, MaskSpec, PixelData, PsdBuilder};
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

    #[test]
    fn import_with_budget_accepts_within_limit_and_rejects_excess_without_partial_state() {
        let mut b = PsdBuilder::new(4, 4);
        b.push_layer(LayerSpec::new("First", 0, 0, 4, 4, PixelData::Rgba8([255, 0, 0, 255].repeat(16))));
        b.push_layer(LayerSpec::new("Second", 0, 0, 4, 4, PixelData::Rgba8([0, 255, 0, 255].repeat(16))));
        b.composite(PixelData::Rgba8([0, 0, 0, 0].repeat(16)));
        let bytes = b.to_bytes().unwrap_or_default();
        assert!(!bytes.is_empty());

        let path = std::path::Path::new("budget.psd");
        // Two 4x4 RGBA layers = 128 bytes total.
        let mut ok_session = Session::new(anicraft_doc::Document::default());
        let ok_res = super::import_with_budget(&mut ok_session, path, &bytes, 128);
        assert!(ok_res.is_ok());
        assert_eq!(ok_session.doc.bitmaps.len(), 2);

        // Budget of 100 bytes admits the first 64-byte layer, then rejects the second before decoding.
        let mut err_session = Session::new(anicraft_doc::Document::default());
        let before_layers = err_session.timeline().layers.len();
        let err_res = super::import_with_budget(&mut err_session, path, &bytes, 100);
        assert!(matches!(err_res, Err(crate::EngineError::Format(ref m)) if m.contains("decoded pixel budget")));
        assert_eq!(err_session.doc.bitmaps.len(), 0);
        assert_eq!(err_session.timeline().layers.len(), before_layers);
    }

    #[test]
    fn import_to_stage_rejects_over_512_mib_psd_before_decoding_layers_and_leaves_stage_clean() {
        let mut b = PsdBuilder::new(4, 4);
        b.push_layer(LayerSpec::new("Small", 0, 0, 2, 2, PixelData::Rgba8([255, 0, 0, 255].repeat(4))));
        b.push_layer(LayerSpec::new("Huge", 0, 0, 2, 2, PixelData::Rgba8([0, 255, 0, 255].repeat(4))));
        b.composite(PixelData::Rgba8([0, 0, 0, 0].repeat(16)));
        let built = b.build();
        assert!(built.is_ok());
        let Ok(mut psd) = built else {
            return;
        };
        // Mutate the second layer's rect to 12000x12000 (~549 MiB RGBA) without changing its
        // 2x2 channel payload: if rgba8() were called, it would fail with a channel-size error
        // instead of the 512 MiB budget error.
        if let Some(rec) = psd.layers_mut().get_mut(1) {
            rec.rect = craft_psd::Rect { top: 0, left: 0, bottom: 12000, right: 12000 };
        }
        let bytes = psd.to_bytes().unwrap_or_default();
        assert!(!bytes.is_empty());

        let path = std::env::temp_dir().join(format!("anicraft-psd-budget-{}.psd", std::process::id()));
        let wrote = std::fs::write(&path, &bytes);
        assert!(wrote.is_ok());

        let mut s = Session::new(anicraft_doc::Document::default());
        let before_layers = s.timeline().layers.len();
        let before_bitmaps = s.doc.bitmaps.len();
        let res = s.execute("file.import", &json!({"path": path.display().to_string()}));
        let _ = std::fs::remove_file(&path);

        assert!(matches!(res, Err(crate::EngineError::Format(ref m)) if m.contains("512 MiB decoded pixel budget")));
        assert_eq!(s.timeline().layers.len(), before_layers);
        assert_eq!(s.doc.bitmaps.len(), before_bitmaps);
    }

    #[test]
    fn import_with_budget_counts_real_and_standard_user_mask_channels() {
        let mut b = PsdBuilder::new(4, 4);
        let mut layer = LayerSpec::new("Masked", 0, 0, 2, 2, PixelData::Rgba8([255, 0, 0, 255].repeat(4)));
        layer.mask = Some(MaskSpec {
            rect: craft_psd::Rect { top: 0, left: 0, bottom: 2, right: 2 },
            data: vec![128, 128, 128, 128],
            default_color: 255,
            disabled: false,
        });
        b.push_layer(layer);
        b.composite(PixelData::Rgba8([0, 0, 0, 0].repeat(16)));
        let bytes = b.to_bytes().unwrap_or_default();
        assert!(!bytes.is_empty());

        let path = std::path::Path::new("masked-budget.psd");
        // 2x2 RGBA (16 bytes) + 2x2 8-bit user mask (4 native + 4 GrayImage = 8 bytes) = 24 bytes total.
        let mut ok_session = Session::new(anicraft_doc::Document::default());
        assert!(super::import_with_budget(&mut ok_session, path, &bytes, 24).is_ok());
        assert_eq!(ok_session.doc.bitmaps.len(), 1);

        // 23 bytes admits the 16-byte layer (and would have admitted a 4-byte 1-bpp-only count)
        // but rejects the 8-byte peak 8-bit mask allocation.
        let mut err_session = Session::new(anicraft_doc::Document::default());
        let before_layers = err_session.timeline().layers.len();
        let err_res = super::import_with_budget(&mut err_session, path, &bytes, 23);
        assert!(matches!(err_res, Err(crate::EngineError::Format(ref m)) if m.contains("decoded pixel budget")));
        assert_eq!(err_session.doc.bitmaps.len(), 0);
        assert_eq!(err_session.timeline().layers.len(), before_layers);

        // When CHANNEL_REAL_USER_MASK (-3) is also present, user_mask_bytes must select it over -2.
        let built = b.build();
        assert!(built.is_ok());
        if let Ok(mut psd) = built {
            if let Some(rec) = psd.layers_mut().get_mut(0) {
                rec.channels.push(craft_psd::ChannelData::new(super::CHANNEL_REAL_USER_MASK, Some(craft_psd::Compression::Raw), vec![255; 4]));
                if let MaskData::Mask(m) = &mut rec.mask {
                    m.real = Some(craft_psd::RealMask {
                        flags: 0,
                        background: 0,
                        rect: craft_psd::Rect { top: 0, left: 0, bottom: 10, right: 10 },
                    });
                }
            }
            assert_eq!(psd.layers().first().and_then(|r| super::user_mask_bytes(r, 8)), Some(Ok(200)));
        }
    }

    #[test]
    fn user_mask_bytes_accounts_for_native_and_gray_buffers_across_depths() {
        let mut b = PsdBuilder::new(16, 16);
        let mut layer = LayerSpec::new("L", 0, 0, 2, 2, PixelData::Rgba8([255, 0, 0, 255].repeat(4)));
        layer.mask = Some(MaskSpec {
            rect: craft_psd::Rect { top: 0, left: 0, bottom: 3, right: 10 },
            data: vec![255; 30],
            default_color: 255,
            disabled: false,
        });
        b.push_layer(layer);
        b.composite(PixelData::Rgba8([0, 0, 0, 0].repeat(256)));
        let built = b.build();
        assert!(built.is_ok());
        let Ok(psd) = built else {
            return;
        };
        let Some(rec) = psd.layers().first() else {
            return;
        };
        // 10x3 mask: ceil(10/8)*3 + 30 = 6 + 30 = 36 bytes at 1-bit; 2x, 3x, 5x at 8/16/32-bit.
        assert_eq!(super::user_mask_bytes(rec, 1), Some(Ok(36)));
        assert_eq!(super::user_mask_bytes(rec, 8), Some(Ok(60)));
        assert_eq!(super::user_mask_bytes(rec, 16), Some(Ok(90)));
        assert_eq!(super::user_mask_bytes(rec, 32), Some(Ok(150)));
        assert_eq!(super::user_mask_bytes(rec, 24), Some(Err(())));
    }

    #[test]
    fn import_to_stage_rejects_32bit_user_mask_whose_gray_output_alone_fits_in_512_mib() {
        let mut b = PsdBuilder::new(4, 4);
        let mut layer = LayerSpec::new("Small32BitWithMask", 0, 0, 2, 2, PixelData::Rgba8([255, 0, 0, 255].repeat(4)));
        layer.mask = Some(MaskSpec {
            rect: craft_psd::Rect { top: 0, left: 0, bottom: 2, right: 2 },
            data: vec![255; 4],
            default_color: 255,
            disabled: false,
        });
        b.push_layer(layer);
        b.composite(PixelData::Rgba8([0, 0, 0, 0].repeat(16)));
        let built = b.build();
        assert!(built.is_ok());
        let Ok(mut psd) = built else {
            return;
        };
        // 32-bit PSD with a 22000x22000 mask: GrayImage alone is 484,000,000 bytes (< 512 MiB),
        // but native (1,936,000,000) + GrayImage (484,000,000) = 2,420,000,000 bytes (> 512 MiB).
        psd.header.depth = 32;
        if let Some(rec) = psd.layers_mut().get_mut(0)
            && let MaskData::Mask(m) = &mut rec.mask
        {
            m.rect = craft_psd::Rect { top: 0, left: 0, bottom: 22000, right: 22000 };
        }
        let bytes = psd.to_bytes().unwrap_or_default();
        assert!(!bytes.is_empty());

        let path = std::env::temp_dir().join(format!("anicraft-psd-32bit-mask-{}.psd", std::process::id()));
        let wrote = std::fs::write(&path, &bytes);
        assert!(wrote.is_ok());

        let mut s = Session::new(anicraft_doc::Document::default());
        let before_layers = s.timeline().layers.len();
        let before_bitmaps = s.doc.bitmaps.len();
        let res = s.execute("file.import", &json!({"path": path.display().to_string()}));
        let _ = std::fs::remove_file(&path);

        assert!(matches!(res, Err(crate::EngineError::Format(ref m)) if m.contains("512 MiB decoded pixel budget")));
        assert_eq!(s.timeline().layers.len(), before_layers);
        assert_eq!(s.doc.bitmaps.len(), before_bitmaps);
    }

    #[test]
    fn import_to_stage_rejects_oversized_user_mask_before_decoding_and_leaves_stage_clean() {
        let mut b = PsdBuilder::new(4, 4);
        let mut layer = LayerSpec::new("SmallWithHugeMask", 0, 0, 2, 2, PixelData::Rgba8([255, 0, 0, 255].repeat(4)));
        layer.mask = Some(MaskSpec {
            rect: craft_psd::Rect { top: 0, left: 0, bottom: 2, right: 2 },
            data: vec![255; 4],
            default_color: 255,
            disabled: false,
        });
        b.push_layer(layer);
        b.composite(PixelData::Rgba8([0, 0, 0, 0].repeat(16)));
        let built = b.build();
        assert!(built.is_ok());
        let Ok(mut psd) = built else {
            return;
        };
        // Set the mask's stored rect to 25000x25000 (~596 MiB > 512 MiB) without changing the
        // 2x2 channel payload: layer.user_mask() is never reached because admit_user_mask rejects first.
        if let Some(rec) = psd.layers_mut().get_mut(0)
            && let MaskData::Mask(m) = &mut rec.mask
        {
            m.rect = craft_psd::Rect { top: 0, left: 0, bottom: 25000, right: 25000 };
        }
        let bytes = psd.to_bytes().unwrap_or_default();
        assert!(!bytes.is_empty());

        let path = std::env::temp_dir().join(format!("anicraft-psd-huge-mask-{}.psd", std::process::id()));
        let wrote = std::fs::write(&path, &bytes);
        assert!(wrote.is_ok());

        let mut s = Session::new(anicraft_doc::Document::default());
        let before_layers = s.timeline().layers.len();
        let before_bitmaps = s.doc.bitmaps.len();
        let res = s.execute("file.import", &json!({"path": path.display().to_string()}));
        let _ = std::fs::remove_file(&path);

        assert!(matches!(res, Err(crate::EngineError::Format(ref m)) if m.contains("512 MiB decoded pixel budget")));
        assert_eq!(s.timeline().layers.len(), before_layers);
        assert_eq!(s.doc.bitmaps.len(), before_bitmaps);
    }
}

