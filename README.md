# vØrk Faces

Finds the faces on your photos and tells who they are, as Immich does, on [vØrk storage](https://github.com/vooteleaer/vork-storage): an app of your own node like any other, on your own machine, nothing sent anywhere.

- **Faces found** on each photo (YuNet), also small ones on group photos (a large picture is looked at in overlapping pieces too), and an embedding of each (SFace): what says who a face is, one person's being near each other.
- **Kept in a library of their own** (`--faces`), the photo's faces as one record each (its content: [`src/format.rs`](src/format.rs)). Embeddings are biometric: that library is held by the nodes doing this (two copies), not by phones, and not shared when a photos library is.
- **Who they are, on the photos:** `person:<id> = "Name"` and `face:<id> = x1,y1,x2,y2` (the face's box, fractions of the picture as shown), what [vØrk Photos](https://github.com/vooteleaer/vork-photos) shows. Faces already tagged (by you, or brought from Immich) say what each person looks like; a face near one person's and clearly nearer than to anyone else's is them. Faces of no one that look alike, three or more on different photos, become a person record with no name (`faces.auto = true`) for you to name. Nothing is ever untagged.

It runs where your photos are, a NAS say, with a token that lets it read the photos libraries and write only people and faces (`vork app add faces --library Photos,faces --write --keys @create,@content,type,photo,photo.face,faces.*,person:*,face:*`):

    vork-faces --photos Photos --faces faces --store /apps --token-file token --models models

[`packaging/truenas.yaml`](packaging/truenas.yaml) is it as a TrueNAS SCALE custom app: no network, one CPU, reaching vorkd through its app socket only. `--dry` says what it would tag without changing a photo (`--crops DIR`: the faces as pictures, to look at).

The models come from [OpenCV Zoo](https://github.com/opencv/opencv_zoo): `models/fetch.sh` gets them, checked by their SHA-256. YuNet is MIT, SFace Apache-2.0. They run with [tract](https://github.com/sonos/tract), in pure Rust, so it builds static (`build-linux.sh`) like the rest of vØrk storage. About 1.6 s a photo on one core.

It builds against [vork-storage](https://github.com/vooteleaer/vork-storage) checked out next to this repository (`../vork-storage`).

## License

[MIT](LICENSE)
