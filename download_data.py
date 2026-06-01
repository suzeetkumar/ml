from pathlib import Path

import requests
from tqdm import tqdm


BUCKET_API = "https://storage.googleapis.com/storage/v1/b/sen1floods11/o"
BUCKET_FILE = "https://storage.googleapis.com/sen1floods11/"
S1_PREFIX = "v1.1/data/flood_events/HandLabeled/S1Hand/"
LABEL_PREFIX = "v1.1/data/flood_events/HandLabeled/LabelHand/"


def list_objects(prefix):
    objects = []
    token = None
    while True:
        params = {"prefix": prefix, "maxResults": 1000}
        if token:
            params["pageToken"] = token
        response = requests.get(BUCKET_API, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        objects.extend(item["name"] for item in payload.get("items", []))
        token = payload.get("nextPageToken")
        if not token:
            return objects


def scene_id(path):
    name = Path(path).name
    return name.replace("_S1Hand.tif", "").replace("_LabelHand.tif", "")


def download(url_path, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return
    with requests.get(BUCKET_FILE + url_path, stream=True, timeout=120) as response:
        response.raise_for_status()
        with destination.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)


def main(scene_count=14):
    s1_paths = list_objects(S1_PREFIX)
    label_paths = list_objects(LABEL_PREFIX)
    labels_by_scene = {scene_id(path): path for path in label_paths}
    pairs = []
    for s1_path in s1_paths:
        sid = scene_id(s1_path)
        if sid in labels_by_scene:
            pairs.append((sid, s1_path, labels_by_scene[sid]))
    pairs = sorted(pairs)[:scene_count]
    if len(pairs) < scene_count:
        raise RuntimeError(f"Only found {len(pairs)} paired scenes")
    for sid, s1_path, label_path in tqdm(pairs, desc="Downloading scenes"):
        download(s1_path, Path("data/raw/S1Hand") / f"{sid}_S1Hand.tif")
        download(label_path, Path("data/raw/LabelHand") / f"{sid}_LabelHand.tif")
    manifest = Path("data/scene_ids.txt")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(sid for sid, _, _ in pairs) + "\n")
    print(f"Downloaded {len(pairs)} paired scenes")


if __name__ == "__main__":
    main()
