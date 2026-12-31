"""Assemble and upload the hosted demo (Hugging Face Space).

    set HF_TOKEN=...            (a token that can write to the Space)
    python space/deploy.py [--space user/name] [--private]

The Space gets this folder, the inference code (bloodcells/), the demo page, the model configuration and five example
images taken from the prepared public datasets. No weights are uploaded: the Space downloads them at start-up from
the private model repository named by its MODEL_REPO variable, using its HF_TOKEN secret (set both in the Space settings).
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image
from bloodcells.data import read_manifest

CODE = ['bloodcells/__init__.py', 'bloodcells/adaptation.py', 'bloodcells/data.py', 'bloodcells/local_demo.py',
        'bloodcells/segment.py', 'bloodcells/stain.py', 'configs/full_classification.json', 'web/index.html']


def examples():
    def first(manifest, **match):
        return next(r for r in read_manifest(manifest) if all(r[k] == v for k, v in match.items()))
    return {
        'cnmc-normal': (first('data/splits/cnmc_val.csv', label='0'), 'C-NMC · normal B cell', 'C-NMC · tế bào B bình thường', 'cell', 'Normal'),
        'cnmc-all': (first('data/splits/cnmc_val.csv', label='1'), 'C-NMC · B-ALL blast', 'C-NMC · blast B-ALL', 'cell', 'Abnormal'),
        'aml-lyt': (first('data/splits/aml_external_test.csv', source_label='LYT'), 'AML set · lymphocyte', 'Bộ AML · lympho', 'cell', 'Normal'),
        'aml-myo': (first('data/splits/aml_external_test.csv', source_label='MYO'), 'AML set · myeloblast', 'Bộ AML · myeloblast', 'cell', 'Abnormal'),
        'bccd-smear': (read_manifest('data/splits/bccd_val.csv')[0], 'BCCD · blood smear', 'BCCD · ảnh phết máu', 'smear', 'White cells'),
    }


def assemble(target):
    for name in ['app.py', 'Dockerfile', 'requirements.txt', 'README.md']:
        shutil.copy(ROOT / 'space' / name, target / name)
    for name in CODE:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, target / name)
    (target / 'examples').mkdir()
    index = {}
    for key, (row, name_en, name_vi, mode, truth) in examples().items():
        Image.open(ROOT / row['path']).convert('RGB').save(target / 'examples' / f'{key}.png')
        index[key] = {'file': f'{key}.png', 'name_en': name_en, 'name_vi': name_vi, 'mode': mode, 'truth': truth}
    (target / 'examples/examples.json').write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--space', default='peterparrker123/fewshot-blood-cell-screening')
    parser.add_argument('--private', action='store_true')
    parser.add_argument('--dry-run', help='only assemble the files into this folder')
    arguments = parser.parse_args()
    if arguments.dry_run:
        target = Path(arguments.dry_run)
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        assemble(target)
        return print('assembled', target)
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ['HF_TOKEN'])
    with tempfile.TemporaryDirectory() as folder:
        assemble(Path(folder))
        api.create_repo(arguments.space, repo_type='space', space_sdk='docker', private=arguments.private, exist_ok=True)
        commit = api.upload_folder(folder_path=folder, repo_id=arguments.space, repo_type='space', commit_message='Deploy hosted demo')
    print(commit.commit_url)


if __name__ == '__main__':
    main()
