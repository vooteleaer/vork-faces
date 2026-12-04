//! `vork-faces --photos LIB[,LIB] --faces LIB [--store DIR] [--token-file FILE]
//! [--models DIR] [--every SECS] [--batch N] [--jobs N] [--once] [--dry]`
//!
//! Finds the faces on the user's photos and tells who they are, as Immich
//! does, on vØrk storage: an app of the user's own node like any other. Each
//! photo's faces (where they are, and their embeddings: what says who a face
//! is) go into a library of their own (`--faces`), held by the nodes doing
//! this and not by phones, as they're biometric; who's on a photo goes onto
//! the photo (`person:<id> = name`, `face:<id> = x1,y1,x2,y2`), and people
//! not known yet become person records with no name, for the user to name.
//!
//! With a token (`vork app add faces --library PHOTOS,FACES --write --keys
//! @create,@content,type,photo,photo.face,faces.*,person:*,face:*`) it can
//! change nothing else of the photos.

mod cluster;
mod detect;
mod format;

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use libvork::{AttrValue, Client, RecordView, Request, Response, TxStep};

fn usage() -> ! {
    eprintln!("vork-faces --photos LIB[,LIB] --faces LIB [--store DIR] [--token-file FILE] [--models DIR] [--every SECS] [--batch N] [--jobs N] [--once] [--dry]");
    std::process::exit(2)
}

/// The largest original read to find faces on (else its preview is).
const MAX_ORIGINAL: u64 = 60 << 20;
/// Types decoded here; others (HEIC, RAW) are looked at by their preview.
const DECODED: [&str; 4] = ["image/jpeg", "image/png", "image/webp", "image/jpg"];
const PERSON: &str = "application/x-person";
/// An original is looked at no bigger than this on its longest side.
const MAX_SIDE: u32 = 2048;
/// Faces records written in one transaction, at most, and at most this
/// long after the first of them was looked at.
const COMMIT: usize = 50;
const COMMIT_TIME: Duration = Duration::from_secs(15);

struct Conn {
    rt: tokio::runtime::Runtime,
    client: Client,
    store: PathBuf,
    token: Option<String>,
}

impl Conn {
    fn open(rt: &tokio::runtime::Runtime, store: &PathBuf, token: &Option<String>) -> Result<Client, String> {
        rt.block_on(async {
            match token {
                Some(t) => Client::connect_app(store, t).await,
                None => Client::connect(store).await,
            }
        })
        .map_err(|e| e.to_string())
    }

    fn call(&mut self, req: Request) -> Result<Response, String> {
        let r = match self.rt.block_on(self.client.call(req.clone())) {
            Ok(r) => r,
            Err(_) => {
                // The daemon restarted: connect again once.
                self.client = Self::open(&self.rt, &self.store, &self.token)?;
                self.rt.block_on(self.client.call(req)).map_err(|e| e.to_string())?
            }
        };
        match r {
            Response::Error { message } => Err(message),
            r => Ok(r),
        }
    }

    fn query(&mut self, ns: &str, terms: &[&str]) -> Result<Vec<RecordView>, String> {
        match self.call(Request::Query { ns: ns.into(), terms: terms.iter().map(|t| t.to_string()).collect(), at: None })? {
            Response::Records { records } => Ok(records),
            other => Err(format!("unexpected answer: {other:?}")),
        }
    }

    fn read(&mut self, ns: &str, cap: &str) -> Result<Vec<u8>, String> {
        let size: u64 = cap.rsplit(':').next().and_then(|s| s.parse().ok()).ok_or("a read-cap without its size")?;
        match self.call(Request::ReadRange { cap: cap.into(), ns: Some(ns.into()), offset: 0, len: size, wait_ms: 120_000 })? {
            Response::Range { data } => Ok(data),
            other => Err(format!("unexpected answer: {other:?}")),
        }
    }

    fn transaction(&mut self, ns: &str, steps: Vec<TxStep>) -> Result<Vec<RecordView>, String> {
        match self.call(Request::Transaction { ns: ns.into(), steps })? {
            Response::Records { records } => Ok(records),
            other => Err(format!("unexpected answer: {other:?}")),
        }
    }
}

fn attr<'a>(r: &'a RecordView, key: &str) -> Option<&'a AttrValue> {
    r.attrs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn text(r: &RecordView, key: &str) -> Option<String> {
    match attr(r, key)? {
        AttrValue::Str(s) => Some(s.clone()),
        AttrValue::Int(n) => Some(n.to_string()),
        _ => None,
    }
}

fn int(r: &RecordView, key: &str) -> Option<i64> {
    match attr(r, key)? {
        AttrValue::Int(n) => Some(*n),
        AttrValue::Str(s) => s.parse().ok(),
        _ => None,
    }
}

fn boxed(v: &AttrValue) -> Option<[f32; 4]> {
    let AttrValue::List(l) = v else { return None };
    let n: Vec<f32> = l
        .iter()
        .filter_map(|v| match v {
            AttrValue::Float(f) => Some(*f as f32),
            AttrValue::Int(i) => Some(*i as f32),
            _ => None,
        })
        .collect();
    <[f32; 4]>::try_from(n).ok()
}

fn box_value(b: &[f32; 4]) -> AttrValue {
    AttrValue::List(b.iter().map(|v| AttrValue::Float((*v as f64 * 10_000.0).round() / 10_000.0)).collect())
}

/// The block for `role` (`preview`, `thumb`; ADR-0026), if it has one of its own.
fn block<'a>(r: &'a RecordView, role: &str) -> Option<&'a String> {
    match attr(r, &format!("block:{role}")) {
        Some(AttrValue::Int(i)) if *i > 0 => r.blocks.get(*i as usize),
        _ => None,
    }
}

/// The picture a photo's faces are looked for on, upright: its preview
/// (already upright, ~1600 pixels: enough, and a tenth of the work of a
/// 30-megapixel original), else its original when decoded here and not too
/// big, scaled down.
fn picture(conn: &mut Conn, ns: &str, r: &RecordView) -> Result<image::RgbImage, String> {
    if let Some(cap) = block(r, "preview") {
        if let Ok(img) = conn.read(ns, cap).and_then(|b| image::load_from_memory(&b).map_err(|e| e.to_string())) {
            return Ok(img.to_rgb8());
        }
    }
    let kind = text(r, "mime").or_else(|| text(r, "type")).unwrap_or_default().to_lowercase();
    let original = r.blocks.first().filter(|cap| DECODED.contains(&kind.as_str()) && cap.rsplit(':').next().and_then(|s| s.parse::<u64>().ok()).is_some_and(|s| s <= MAX_ORIGINAL));
    if let Some(cap) = original {
        if let Ok(img) = conn.read(ns, cap).and_then(|b| image::load_from_memory(&b).map_err(|e| e.to_string())) {
            let img = if img.width().max(img.height()) > MAX_SIDE { img.resize(MAX_SIDE, MAX_SIDE, image::imageops::FilterType::Triangle) } else { img };
            return Ok(upright(img, int(r, "exif.orientation").unwrap_or(1)).to_rgb8());
        }
    }
    let cap = block(r, "thumb").ok_or("no picture to look at (its type isn't read here, and it has no preview)")?;
    Ok(image::load_from_memory(&conn.read(ns, cap)?).map_err(|e| e.to_string())?.to_rgb8())
}

/// Turned as EXIF `orientation` says.
fn upright(img: image::DynamicImage, orientation: i64) -> image::DynamicImage {
    match orientation {
        2 => img.fliph(),
        3 => img.rotate180(),
        4 => img.flipv(),
        5 => img.rotate90().fliph(),
        6 => img.rotate90(),
        7 => img.rotate270().fliph(),
        8 => img.rotate270(),
        _ => img,
    }
}

/// A library as every node knows it (its name is each node's own): its
/// creator's writer key, from its address (`vork-ch:1:<writer>:<read key>`;
/// not the read key, which is no business of the faces library's).
fn library_id(address: &str) -> Option<String> {
    address.split(':').nth(2).filter(|w| w.len() == 64).map(str::to_string)
}

struct Service {
    conn: Conn,
    /// The photos libraries' IDs (`library_id`), by their names here.
    ids: HashMap<String, String>,
    models: detect::Models,
    photos: Vec<String>,
    faces: String,
    batch: usize,
    /// Photos looked at at once (`--jobs`).
    jobs: usize,
    /// Says what it would tag, changing no photo.
    dry: bool,
    /// With `dry`: the new people's faces as pictures here, to see.
    crops: Option<PathBuf>,
    /// Faces read from the faces library: by its content's read-cap.
    cache: HashMap<String, Vec<format::Face>>,
}

impl Service {
    /// The faces library's record of a photo: (library here, ID).
    fn photo_of(&self, r: &RecordView) -> Option<(String, String)> {
        let lib = text(r, "faces.library")?;
        let ns = self.ids.iter().find(|(_, id)| **id == lib)?.0.clone();
        Some((ns, text(r, "faces.photo")?))
    }

    /// Looks at photos with no faces record (or one by other models), at
    /// most `batch`, `jobs` at a time: how many it looked at. Each worker
    /// reads and looks on a connection of its own; the records are written
    /// here, in order of finishing.
    fn find(&mut self) -> Result<usize, String> {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        let index: HashMap<(String, String), RecordView> = self.conn.query(&self.faces, &[])?.into_iter().filter_map(|r| Some((self.photo_of(&r)?, r))).collect();
        // What to look at: (library, photo, its faces record if it has one).
        let mut todo: Vec<(String, RecordView, Option<String>)> = Vec::new();
        'libraries: for ns in self.photos.clone() {
            for r in self.conn.query(&ns, &["type^=image/"])?.into_iter().filter(|r| !r.blocks.is_empty()) {
                let had = index.get(&(ns.clone(), r.id.clone()));
                if had.is_some_and(|h| text(h, "faces.model").as_deref() == Some(detect::MODEL)) {
                    continue;
                }
                if todo.len() >= self.batch {
                    break 'libraries;
                }
                todo.push((ns.clone(), r, had.map(|h| h.id.clone())));
            }
        }
        let started = Instant::now();
        let next = AtomicUsize::new(0);
        let mut done = 0;
        let mut failed: Option<String> = None;
        let mut steps: Vec<TxStep> = Vec::new();
        let mut since = Instant::now();
        // The faces records looked at so far, as one transaction.
        let commit = |conn: &mut Conn, faces: &str, jobs: usize, steps: &mut Vec<TxStep>, done: &mut usize, failed: &mut Option<String>, next: &AtomicUsize, all: usize| {
            if steps.is_empty() {
                return;
            }
            let n = steps.len();
            match conn.transaction(faces, std::mem::take(steps)) {
                Ok(_) => {
                    let before = *done;
                    *done += n;
                    if *done / 50 > before / 50 {
                        eprintln!("vork-faces: {} photo(s) looked at, {:.2} s each ({} at a time)", *done, started.elapsed().as_secs_f32() / *done as f32, jobs);
                    }
                }
                Err(e) => {
                    next.store(all, Relaxed);
                    failed.get_or_insert(e);
                }
            }
        };
        std::thread::scope(|s| {
            type Looked = Result<(Vec<format::Face>, u32, u32, Option<String>), String>;
            let (tx, rx) = std::sync::mpsc::channel::<(usize, Looked)>();
            for _ in 0..self.jobs.max(1) {
                let tx = tx.clone();
                let (todo, next, models) = (&todo, &next, &self.models);
                let (store, token) = (self.conn.store.clone(), self.conn.token.clone());
                s.spawn(move || {
                    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().expect("runtime");
                    let client = match Conn::open(&rt, &store, &token) {
                        Ok(c) => c,
                        Err(e) => {
                            let _ = tx.send((usize::MAX, Err(e)));
                            return;
                        }
                    };
                    let mut conn = Conn { rt, client, store, token };
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        let Some((ns, r, _)) = todo.get(i) else { break };
                        let looked = match picture(&mut conn, ns, r) {
                            Ok(img) => models.faces(&img).map(|f| (f, img.width(), img.height(), None)),
                            // Not to be tried again each round: said, with no faces.
                            Err(e) => Ok((Vec::new(), 0, 0, Some(e))),
                        };
                        if tx.send((i, looked)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(tx);
            for (i, looked) in rx {
                let (found, w, h, why) = match looked {
                    Ok(l) => l,
                    Err(e) => {
                        // The models or a worker's connection failing: the
                        // rest waits for the next round.
                        next.store(todo.len(), Relaxed);
                        failed.get_or_insert(e);
                        continue;
                    }
                };
                let (ns, r, had) = &todo[i];
                let mut attrs = vec![
                    ("faces.library".into(), AttrValue::Str(self.ids[ns].clone())),
                    ("faces.photo".into(), AttrValue::Str(r.id.clone())),
                    ("faces.model".into(), AttrValue::Str(detect::MODEL.into())),
                    ("faces.count".into(), AttrValue::Int(found.len() as i64)),
                    ("faces.width".into(), AttrValue::Int(w as i64)),
                    ("faces.height".into(), AttrValue::Int(h as i64)),
                ];
                if let Some(e) = &why {
                    eprintln!("vork-faces: {ns}/{}: {e}", r.id);
                    attrs.push(("faces.unread".into(), AttrValue::Str(e.chars().take(200).collect())));
                }
                let data = Some(format::encode(&found));
                let step = match had {
                    Some(h) => TxStep::Set { id: h.clone(), attrs, unset: vec!["faces.unread".into()], data, blocks: None },
                    None => TxStep::Create { attrs, data },
                };
                if steps.is_empty() {
                    since = Instant::now();
                }
                steps.push(step);
                if steps.len() >= COMMIT || since.elapsed() >= COMMIT_TIME {
                    commit(&mut self.conn, &self.faces, self.jobs, &mut steps, &mut done, &mut failed, &next, todo.len());
                }
            }
            commit(&mut self.conn, &self.faces, self.jobs, &mut steps, &mut done, &mut failed, &next, todo.len());
        });
        match failed {
            Some(e) if done == 0 => Err(e),
            Some(e) => {
                eprintln!("vork-faces: {e}");
                Ok(done)
            }
            None => Ok(done),
        }
    }

    /// Tags faces with who they are: those known, and new people for faces
    /// of no one that look alike.
    fn tag(&mut self) -> Result<(), String> {
        // Every face found, with the photo's size it was found at.
        let mut found: Vec<cluster::Found> = Vec::new();
        for r in self.conn.query(&self.faces, &[])? {
            let (Some(photo), Some(cap)) = (self.photo_of(&r), r.blocks.first().cloned()) else { continue };
            let faces = match self.cache.get(&cap) {
                Some(f) => f.clone(),
                None => {
                    let f = format::decode(&self.conn.read(&self.faces, &cap)?)?;
                    self.cache.insert(cap, f.clone());
                    f
                }
            };
            let (w, h) = (int(&r, "faces.width").unwrap_or(0) as f32, int(&r, "faces.height").unwrap_or(0) as f32);
            for f in faces {
                let side = ((f.bbox[2] - f.bbox[0]) * w).min((f.bbox[3] - f.bbox[1]) * h);
                found.push(cluster::Found { photo: photo.clone(), bbox: f.bbox, side, score: f.score, embedding: f.embedding });
            }
        }
        // Who's on each photo already, and the people there are.
        let mut tags: HashMap<(String, String), Vec<cluster::Tag>> = HashMap::new();
        let mut names: HashMap<String, String> = HashMap::new();
        for ns in self.photos.clone() {
            for r in self.conn.query(&ns, &[&format!("type={PERSON}")])? {
                names.insert(r.id.clone(), text(&r, "name").unwrap_or_default());
            }
            for r in self.conn.query(&ns, &["type^=image/"])? {
                let mut t: Vec<cluster::Tag> = r
                    .attrs
                    .iter()
                    .filter_map(|(k, v)| Some((k.strip_prefix("person:")?, v)))
                    .map(|(p, v)| {
                        // The name a photo gives: the person may be a contact
                        // in a library not seen here.
                        if let AttrValue::Str(n) = v {
                            if !n.is_empty() {
                                names.entry(p.to_string()).or_insert_with(|| n.clone());
                            }
                        }
                        cluster::Tag { person: p.to_string(), bbox: attr(&r, &format!("face:{p}")).and_then(boxed), not: false }
                    })
                    .collect();
                // Faces the user said aren't someone's (vork-photos' `notface:`).
                t.extend(r.attrs.iter().filter_map(|(k, v)| {
                    let p = k.strip_prefix("notface:")?;
                    Some(cluster::Tag { person: p.to_string(), bbox: Some(boxed(v)?), not: true })
                }));
                if !t.is_empty() {
                    tags.insert((ns.clone(), r.id.clone()), t);
                }
            }
        }
        let plan = cluster::plan(&found, &tags);
        if plan.tags.is_empty() {
            return Ok(());
        }
        if self.dry {
            let mut by: HashMap<String, usize> = HashMap::new();
            for (_, w) in &plan.tags {
                if let cluster::Who::Known(p) = w {
                    *by.entry(names.get(p).cloned().unwrap_or_else(|| p.clone())).or_default() += 1;
                }
            }
            eprintln!("vork-faces: would tag (dry run): {by:?}; new people: {:?} face(s); {} face(s) in all", plan.new.iter().map(Vec::len).collect::<Vec<_>>(), found.len());
            if let Some(dir) = self.crops.clone() {
                let _ = std::fs::create_dir_all(&dir);
                let mut sheets: Vec<(String, Vec<usize>)> = plan.new.iter().enumerate().map(|(n, f)| (format!("new{n}"), f.clone())).collect();
                let mut known: HashMap<String, Vec<usize>> = HashMap::new();
                for (i, w) in &plan.tags {
                    if let cluster::Who::Known(p) = w {
                        known.entry(names.get(p).cloned().unwrap_or_else(|| p.clone())).or_default().push(*i);
                    }
                }
                sheets.extend(known);
                for (name, list) in sheets {
                    for (k, &i) in list.iter().enumerate() {
                        let f = &found[i];
                        let Ok(Response::Records { records }) = self.conn.call(Request::RecordGet { ns: f.photo.0.clone(), id: f.photo.1.clone() }) else { continue };
                        let Some(r) = records.first() else { continue };
                        let Ok(img) = picture(&mut self.conn, &f.photo.0, r) else { continue };
                        let (w, h) = (img.width() as f32, img.height() as f32);
                        let [x1, y1, x2, y2] = f.bbox;
                        let pad = (x2 - x1).max(y2 - y1) * 0.4;
                        let (l, t) = (((x1 - pad) * w).max(0.0) as u32, ((y1 - pad) * h).max(0.0) as u32);
                        let (r_, b) = (((x2 + pad) * w).min(w) as u32, ((y2 + pad) * h).min(h) as u32);
                        let cut = image::imageops::crop_imm(&img, l, t, r_.saturating_sub(l).max(1), b.saturating_sub(t).max(1)).to_image();
                        let _ = image::imageops::resize(&cut, 160, 160, image::imageops::FilterType::Triangle).save(dir.join(format!("{name}-{k}.png")));
                    }
                }
            }
            return Ok(());
        }
        // New people first, each in the library most of their photos are in.
        let mut new_ids: Vec<String> = Vec::new();
        for faces in &plan.new {
            let mut count: HashMap<&str, usize> = HashMap::new();
            for &i in faces {
                *count.entry(found[i].photo.0.as_str()).or_default() += 1;
            }
            let ns = count.into_iter().max_by_key(|(n, c)| (*c, std::cmp::Reverse(*n))).map(|(n, _)| n.to_string()).unwrap_or_default();
            // Their picture: the clearest face of them in that library.
            let face = faces.iter().map(|&i| &found[i]).find(|f| f.photo.0 == ns).expect("one in it");
            let attrs = vec![
                ("type".into(), AttrValue::Str(PERSON.into())),
                ("photo".into(), AttrValue::Str(face.photo.1.clone())),
                ("photo.face".into(), box_value(&face.bbox)),
                ("faces.auto".into(), AttrValue::Bool(true)),
            ];
            let made = self.conn.transaction(&ns, vec![TxStep::Create { attrs, data: None }])?;
            new_ids.push(made.first().map(|r| r.id.clone()).ok_or("no record made")?);
        }
        // Then the photos, by library, 200 at a time.
        let mut steps: HashMap<String, Vec<TxStep>> = HashMap::new();
        for (i, who) in &plan.tags {
            let f = &found[*i];
            let id = match who {
                cluster::Who::Known(p) => p.clone(),
                cluster::Who::New(n) => new_ids[*n].clone(),
            };
            let name = names.get(&id).cloned().unwrap_or_default();
            steps.entry(f.photo.0.clone()).or_default().push(TxStep::Set {
                id: f.photo.1.clone(),
                attrs: vec![(format!("person:{id}"), AttrValue::Str(name)), (format!("face:{id}"), box_value(&f.bbox))],
                unset: Vec::new(),
                data: None,
                blocks: None,
            });
        }
        let known = plan.tags.iter().filter(|(_, w)| matches!(w, cluster::Who::Known(_))).count();
        for (ns, list) in steps {
            let mut list = list.into_iter().peekable();
            while list.peek().is_some() {
                self.conn.transaction(&ns, list.by_ref().take(200).collect())?;
            }
        }
        eprintln!("vork-faces: {known} face(s) tagged with people known, {} new person(s) with {} face(s)", plan.new.len(), plan.tags.len() - known);
        Ok(())
    }
}

/// Library `ns`'s ID (`library_id`).
fn conn_info(conn: &mut Conn, ns: &str) -> Result<String, String> {
    match conn.call(Request::NsInfo { ns: ns.into() })? {
        Response::Namespace(v) => library_id(&v.address).ok_or_else(|| format!("an address unlike one: {}", v.address)),
        other => Err(format!("unexpected answer: {other:?}")),
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut store, mut token_file, mut models, mut photos, mut faces) = (None, None, PathBuf::from("models"), Vec::new(), None);
    let (mut every, mut batch, mut once, mut dry, mut crops) = (600u64, 500usize, false, false, None);
    let mut jobs = 4usize;
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--store" => store = Some(PathBuf::from(val())),
            "--token-file" => token_file = Some(PathBuf::from(val())),
            "--models" => models = PathBuf::from(val()),
            "--photos" => photos = val().split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
            "--faces" => faces = Some(val()),
            "--every" => every = val().parse().unwrap_or_else(|_| usage()),
            "--batch" => batch = val().parse().unwrap_or_else(|_| usage()),
            "--jobs" => jobs = val().parse().ok().filter(|&n: &usize| n >= 1).unwrap_or_else(|| usage()),
            "--once" => once = true,
            "--dry" => dry = true,
            "--crops" => crops = Some(PathBuf::from(val())),
            _ => usage(),
        }
    }
    let (Some(faces), false) = (faces, photos.is_empty()) else { usage() };
    if photos.contains(&faces) {
        eprintln!("vork-faces: the faces library can't be a photos library: embeddings are kept apart");
        std::process::exit(2);
    }
    let store = store.or_else(|| std::env::var_os("VORK_STORE").map(PathBuf::from)).unwrap_or_else(|| PathBuf::from("."));
    let token = token_file.map(|f| std::fs::read_to_string(&f).unwrap_or_else(|e| panic!("{}: {e}", f.display())).trim().to_string());
    let models = detect::Models::load(&models).unwrap_or_else(|e| {
        eprintln!("vork-faces: {e} (models/fetch.sh gets them)");
        std::process::exit(1)
    });
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().expect("runtime");
    let mut connected = None;
    while connected.is_none() {
        match Conn::open(&rt, &store, &token) {
            Ok(c) => connected = Some(c),
            Err(e) if once => {
                eprintln!("vork-faces: {e}");
                std::process::exit(1)
            }
            Err(e) => {
                eprintln!("vork-faces: {e}; trying again in 30 s");
                std::thread::sleep(Duration::from_secs(30));
            }
        }
    }
    let mut conn = Conn { rt, client: connected.unwrap(), store, token };
    let mut ids = HashMap::new();
    for ns in &photos {
        match conn_info(&mut conn, ns) {
            Ok(id) => {
                ids.insert(ns.clone(), id);
            }
            Err(e) => {
                eprintln!("vork-faces: library {ns}: {e}");
                std::process::exit(1)
            }
        }
    }
    let mut s = Service { conn, ids, models, photos, faces, batch, jobs, dry, crops, cache: HashMap::new() };
    eprintln!("vork-faces: faces on {} into {}", s.photos.join(", "), s.faces);
    loop {
        let looked = s.find().unwrap_or_else(|e| {
            eprintln!("vork-faces: finding faces: {e}");
            0
        });
        if let Err(e) = s.tag() {
            eprintln!("vork-faces: telling who they are: {e}");
        }
        if once {
            break;
        }
        // A full batch: more to look at, at once.
        if looked < s.batch {
            std::thread::sleep(Duration::from_secs(every));
        }
    }
}
