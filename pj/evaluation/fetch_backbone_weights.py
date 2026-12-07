"""Fetch selected official x2 checkpoints with checked, resumable HTTP ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import time
import zipfile

import requests

MODELS = {
    'hat_l': dict(id='16xtMezHvckdWEuSiOxcO-dgOlsI0rEUg',
                  filename='HAT-L_SRx2_ImageNet-pretrain.pth',
                  folder='https://drive.google.com/drive/folders/1HpmReFfoUqUbnAOQ7rvOeNU3uf_m69w0'),
    'atd_v2': dict(id='1x57Aufb__l04x5QUl7GQwLgRuwXAGR-S',
                   filename='ATDv2_001_SRx2_finetune.pth',
                   folder='https://drive.google.com/drive/folders/1nz0I798GM8HkPYVZCLe8i9LAK31mpYQs',
                   official_subfolder='v2/SR/001_ATD_SRx2_finetune.pth'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', required=True, choices=MODELS)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    model = MODELS[args.variant]
    url = 'https://drive.usercontent.google.com/download?id=' + model['id'] + '&export=download&confirm=t'
    size = None
    for attempt in range(8):
        try:
            with requests.get(url, headers={'Range': 'bytes=0-1023'}, stream=True, timeout=(15, 45)) as response:
                match = re.fullmatch(r'bytes 0-1023/(\d+)', response.headers.get('Content-Range', ''))
                assert response.status_code == 206 and match, dict(response.headers)
                assert next(response.iter_content(16)).startswith(b'PK\x03\x04')
                size = int(match.group(1))
                assert 4 * 1024 ** 2 < size < 500 * 1024 ** 2
            break
        except (requests.RequestException, AssertionError, StopIteration) as error:
            print('Metadata request retry', attempt + 1, type(error).__name__, flush=True)
            if attempt == 7:
                raise
            time.sleep(min(2 ** attempt, 15))
    args.directory.mkdir(parents=True, exist_ok=True)
    output = args.directory / model['filename']
    if output.exists():
        assert output.stat().st_size == size
    else:
        spec = importlib.util.spec_from_file_location('weight_ranges', Path(__file__).with_name('fetch_realsr.py'))
        ranges = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ranges)
        ranges.URL, ranges.SIZE = url, size
        chunk = 8 * 1024 ** 2
        parts = args.directory / (model['filename'] + '.ranges')
        parts.mkdir(exist_ok=True)
        starts = list(range(0, size, chunk))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(ranges.fetch_part, parts, start, chunk) for start in starts]
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                print(args.variant, 'verified ranges', done, '/', len(starts), flush=True)
        temporary = output.with_suffix('.assembled.part')
        with temporary.open('wb') as stream:
            for start in starts:
                stream.write((parts / f'{start:012d}.bin').read_bytes())
        assert temporary.stat().st_size == size
        with zipfile.ZipFile(temporary) as archive:
            assert archive.testzip() is None
        temporary.replace(output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    metadata = dict(**model, variant=args.variant, bytes=size, sha256=digest,
                    source='official author Google Drive folder', download_url=url,
                    validation='Every HTTP Content-Range and length checked; ZIP CRC verified.')
    output.with_suffix(output.suffix + '.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    main()
