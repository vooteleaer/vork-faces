//! Who each face is. Faces already tagged on their photos (`person:<id>`
//! with `face:<id>`: by the user, or brought from Immich) say what each
//! person looks like; a face near enough to one person's, and clearly
//! nearer than to anyone else's, is that person. Faces left over that are
//! near each other, three or more, are someone not known yet: a person of
//! their own, without a name until the user gives one.
//!
//! Nothing here is ever untagged: what's on the photos stays, and only
//! faces with no one yet are given someone.

use std::collections::HashMap;

/// A face found on a photo.
#[derive(Debug, Clone)]
pub struct Found {
    /// The photo: (library, record ID).
    pub photo: (String, String),
    /// Its box, fractions of the picture as shown.
    pub bbox: [f32; 4],
    /// Its shorter side in pixels of the picture looked at.
    pub side: f32,
    pub score: f32,
    pub embedding: Vec<f32>,
}

/// A person tagged on a photo: who, and their face's box there if it says.
#[derive(Debug, Clone)]
pub struct Tag {
    pub person: String,
    pub bbox: Option<[f32; 4]>,
    /// The face in `bbox` is not theirs (the user said so: `notface:`).
    pub not: bool,
}

/// Who a face is: someone known, or the `n`th new person of a plan.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Who {
    Known(String),
    New(usize),
}

#[derive(Debug, Default)]
pub struct Plan {
    /// Faces (indices into those given) to tag, and who they are.
    pub tags: Vec<(usize, Who)>,
    /// New people: their faces, the clearest first.
    pub new: Vec<Vec<usize>>,
}

/// Near enough to someone's faces to be them (cosine of embeddings, the
/// mean of the three nearest).
pub const SAME: f32 = 0.42;
/// And that much nearer than to the next person.
pub const MARGIN: f32 = 0.04;
/// Faces this near are one person's when grouping those of no one.
pub const GROUP: f32 = 0.50;
/// A new person needs this many faces…
pub const MIN_GROUP: usize = 3;
/// …each at least this many pixels and this sure, to be taken.
pub const MIN_SIDE: f32 = 40.0;
pub const MIN_SCORE: f32 = 0.9;

fn cos(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// How much two boxes (x1, y1, x2, y2) overlap: intersection over union.
fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = w * h;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Who `faces` are, given the tags on their photos (by photo).
pub fn plan(faces: &[Found], tags: &HashMap<(String, String), Vec<Tag>>) -> Plan {
    // Faces already someone's: the tagged box they match.
    let mut whose: Vec<Option<String>> = vec![None; faces.len()];
    let mut by_photo: HashMap<&(String, String), Vec<usize>> = HashMap::new();
    for (i, f) in faces.iter().enumerate() {
        by_photo.entry(&f.photo).or_default().push(i);
    }
    for (photo, list) in &by_photo {
        for t in tags.get(*photo).into_iter().flatten().filter(|t| !t.not) {
            let Some(b) = t.bbox else { continue };
            let best = list.iter().copied().filter(|&i| whose[i].is_none()).max_by(|&x, &y| iou(&faces[x].bbox, &b).total_cmp(&iou(&faces[y].bbox, &b)));
            if let Some(i) = best.filter(|&i| iou(&faces[i].bbox, &b) >= 0.3) {
                whose[i] = Some(t.person.clone());
            }
        }
    }
    // What each person looks like.
    let mut known: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, w) in whose.iter().enumerate() {
        if let Some(p) = w {
            known.entry(p.as_str()).or_default().push(i);
        }
    }
    let on_photo = |photo: &(String, String), person: &str| tags.get(photo).is_some_and(|t| t.iter().any(|t| !t.not && t.person == person));
    // A face the user said isn't `person`'s.
    let not_theirs = |f: &Found, person: &str| {
        tags.get(&f.photo).is_some_and(|t| t.iter().any(|t| t.not && t.person == person && t.bbox.is_some_and(|b| iou(&f.bbox, &b) >= 0.3)))
    };

    // Faces of no one: someone known, if near enough and clearly so. One
    // face per person per photo: the nearest.
    let mut plan = Plan::default();
    let mut taken: HashMap<(&(String, String), String), (usize, f32)> = HashMap::new();
    for (i, f) in faces.iter().enumerate() {
        if whose[i].is_some() {
            continue;
        }
        let mut scores: Vec<(&str, f32)> = known
            .iter()
            .map(|(p, ex)| {
                let mut sims: Vec<f32> = ex.iter().map(|&j| cos(&f.embedding, &faces[j].embedding)).collect();
                sims.sort_by(|a, b| b.total_cmp(a));
                let top = &sims[..sims.len().min(3)];
                (*p, top.iter().sum::<f32>() / top.len() as f32)
            })
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        let Some(&(best, s)) = scores.first() else { continue };
        let next = scores.get(1).map_or(-1.0, |x| x.1);
        if s < SAME || s - next < MARGIN || on_photo(&f.photo, best) || not_theirs(f, best) {
            continue;
        }
        let key = (&f.photo, best.to_string());
        if taken.get(&key).is_none_or(|&(_, t)| s > t) {
            taken.insert(key, (i, s));
        }
    }
    let mut assigned: Vec<(usize, String)> = taken.into_iter().map(|((_, p), (i, _))| (i, p)).collect();
    assigned.sort();
    for (i, p) in &assigned {
        whose[*i] = Some(p.clone());
        plan.tags.push((*i, Who::Known(p.clone())));
    }

    // Those left, clear enough: grouped (DBSCAN: a face with MIN_GROUP − 1
    // others near it starts or grows a group).
    let left: Vec<usize> = (0..faces.len()).filter(|&i| whose[i].is_none() && faces[i].side >= MIN_SIDE && faces[i].score >= MIN_SCORE).collect();
    let near: Vec<Vec<usize>> = left
        .iter()
        .map(|&i| (0..left.len()).filter(|&k| left[k] != i && cos(&faces[i].embedding, &faces[left[k]].embedding) >= GROUP).collect())
        .collect();
    let mut group: Vec<Option<usize>> = vec![None; left.len()];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for start in 0..left.len() {
        if group[start].is_some() || near[start].len() + 1 < MIN_GROUP {
            continue;
        }
        let g = groups.len();
        groups.push(Vec::new());
        let mut todo = vec![start];
        group[start] = Some(g);
        while let Some(k) = todo.pop() {
            groups[g].push(k);
            if near[k].len() + 1 < MIN_GROUP {
                continue; // at the edge: in the group, not growing it
            }
            for &m in &near[k] {
                if group[m].is_none() {
                    group[m] = Some(g);
                    todo.push(m);
                }
            }
        }
    }
    for members in groups {
        // One face per photo: the one nearest the others.
        let mut best: HashMap<&(String, String), (usize, f32)> = HashMap::new();
        for &k in &members {
            let i = left[k];
            let s: f32 = members.iter().map(|&m| cos(&faces[i].embedding, &faces[left[m]].embedding)).sum();
            let e = best.entry(&faces[i].photo).or_insert((i, s));
            if s > e.1 {
                *e = (i, s);
            }
        }
        if best.len() < MIN_GROUP {
            continue;
        }
        let mut chosen: Vec<(usize, f32)> = best.into_values().collect();
        chosen.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let n = plan.new.len();
        for &(i, _) in &chosen {
            plan.tags.push((i, Who::New(n)));
        }
        plan.new.push(chosen.into_iter().map(|(i, _)| i).collect());
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit vector mostly along axis `a`, a little along `b`.
    fn e(a: usize, b: usize, w: f32) -> Vec<f32> {
        let mut v = vec![0.0; 8];
        v[a] = 1.0;
        v[b] += w;
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.into_iter().map(|x| x / n).collect()
    }

    fn face(photo: &str, x: f32, emb: Vec<f32>) -> Found {
        Found { photo: ("photos".into(), photo.into()), bbox: [x, 0.1, x + 0.1, 0.2], side: 80.0, score: 0.95, embedding: emb }
    }

    #[test]
    fn known_people_and_new_ones() {
        let faces = vec![
            face("p1", 0.1, e(0, 1, 0.1)), // Mikk, tagged
            face("p1", 0.5, e(2, 3, 0.1)), // someone else on the same photo
            face("p2", 0.1, e(0, 1, 0.2)), // Mikk again: to be tagged
            face("p3", 0.1, e(4, 5, 0.1)), // a stranger, three times
            face("p4", 0.1, e(4, 5, 0.2)),
            face("p5", 0.1, e(4, 6, 0.15)),
            face("p6", 0.1, e(7, 6, 0.1)), // once only: no one
        ];
        let mut tags = HashMap::new();
        tags.insert(("photos".to_string(), "p1".to_string()), vec![Tag { person: "mikk".into(), bbox: Some([0.11, 0.1, 0.2, 0.2]), not: false }]);
        let p = plan(&faces, &tags);
        assert!(p.tags.contains(&(2, Who::Known("mikk".into()))));
        assert!(!p.tags.iter().any(|(i, _)| *i == 0), "a face tagged already stays as it is");
        assert!(!p.tags.iter().any(|(i, _)| *i == 1), "not like Mikk, and alone");
        assert_eq!(p.new.len(), 1);
        let mut new = p.new[0].clone();
        new.sort();
        assert_eq!(new, [3, 4, 5]);
        assert!(!p.tags.iter().any(|(i, _)| *i == 6));
    }

    #[test]
    fn one_face_per_person_per_photo() {
        // Two faces like Mikk on one photo: only the nearer is him.
        let faces = vec![face("p1", 0.1, e(0, 1, 0.1)), face("p2", 0.1, e(0, 1, 0.3)), face("p2", 0.5, e(0, 1, 0.12))];
        let mut tags = HashMap::new();
        tags.insert(("photos".to_string(), "p1".to_string()), vec![Tag { person: "mikk".into(), bbox: Some([0.1, 0.1, 0.2, 0.2]), not: false }]);
        let p = plan(&faces, &tags);
        assert_eq!(p.tags, [(2, Who::Known("mikk".into()))]);
    }

    #[test]
    fn between_two_people_is_no_one() {
        // As near to Mikk as to Lauri: neither.
        let faces = vec![face("p1", 0.1, e(0, 1, 0.0)), face("p2", 0.1, e(1, 0, 0.0)), face("p3", 0.1, e(0, 1, 1.0))];
        let mut tags = HashMap::new();
        tags.insert(("photos".to_string(), "p1".to_string()), vec![Tag { person: "mikk".into(), bbox: Some([0.1, 0.1, 0.2, 0.2]), not: false }]);
        tags.insert(("photos".to_string(), "p2".to_string()), vec![Tag { person: "lauri".into(), bbox: Some([0.1, 0.1, 0.2, 0.2]), not: false }]);
        assert!(plan(&faces, &tags).tags.is_empty());
    }

    #[test]
    fn not_them_stays_so() {
        // Like Mikk, but the user said this face on p2 isn't him.
        let faces = vec![face("p1", 0.1, e(0, 1, 0.1)), face("p2", 0.1, e(0, 1, 0.2))];
        let mut tags = HashMap::new();
        tags.insert(("photos".to_string(), "p1".to_string()), vec![Tag { person: "mikk".into(), bbox: Some([0.1, 0.1, 0.2, 0.2]), not: false }]);
        tags.insert(("photos".to_string(), "p2".to_string()), vec![Tag { person: "mikk".into(), bbox: Some([0.1, 0.1, 0.2, 0.2]), not: true }]);
        assert!(plan(&faces, &tags).tags.is_empty());
    }
}
