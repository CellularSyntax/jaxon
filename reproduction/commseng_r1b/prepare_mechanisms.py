"""Generate private CoreNEURON inputs from a separately obtained PyFibers sdist."""
from pathlib import Path
import argparse, hashlib, tarfile, datetime

SDIST = '5f980e37bf828448eca7a810d1f0757230edd275a500b0b7d8f6d76b338b1f31'
EXPECTED = {
    'RattayAberham.mod': '37e1fd3aadb810d3a453c7e91c3500d2aa8127c0a3dc33872d53c80966a5b519',
    'kdr.mod': 'de0731a41ace56f959ff989d0f29dd226b83bfa1df0911363879f7be77c6c921',
    'nahh.mod': '103e721bdc3ea3e35c4f3d45299aae3eef39b7f6d5ff86baa3ea9b17809f5af7',
}
def digest(data):
    return hashlib.sha256(data).hexdigest()

def adapt(name, data):
    lines = data.decode('utf-8').splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.lstrip().startswith('GLOBAL '):
            line = line.rstrip().replace('GLOBAL ', 'RANGE ', 1)
            if name == 'nahh.mod':
                line = line.replace(',', ', ')
            lines[i] = line + '  : formerly GLOBAL (written per instance) -> RANGE for CoreNEURON-GPU thread safety\n'
        elif name == 'RattayAberham.mod' and line.lstrip().startswith('TABLE '):
            lines[i] = line.rstrip().replace('TABLE ', ': TABLE ', 1) + '  : TABLE unsupported in CoreNEURON GPU builds\n'
    result = ''.join(lines).encode()
    if digest(result) != EXPECTED[name]:
        raise ValueError(f'Unexpected benchmark mechanism checksum for {name}')
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sdist', type=Path, help='Official pyfibers-0.8.5.tar.gz. Review its LICENSE first.')
    parser.add_argument('output', type=Path, help='A new private directory outside the repository')
    args = parser.parse_args()
    if digest(args.sdist.read_bytes()) != SDIST:
        parser.error('Expected the original PyPI 0.8.5 source archive')
    if any((p/'.git').exists() or (p/'pyproject.toml').exists() for p in args.output.resolve().parents):
        parser.error('Keep local third-party sources outside the repository')
    root = 'pyfibers-0.8.5/'
    with tarfile.open(args.sdist, mode='r:gz') as archive:
        files = {name: adapt(name, archive.extractfile(root+'src/pyfibers/MOD/'+name).read()) for name in EXPECTED}
        files['LICENSE'] = archive.extractfile(root+'LICENSE').read()
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (args.output/name).write_bytes(data)
        print(digest(data), name)
    (args.output/'CHANGES.txt').write_text(
        f'{datetime.date.today()} Local benchmark conversion of PyFibers 0.8.5. See LICENSE.\n'
        'All three mechanisms use instance-specific RANGE variables for rates. '
        'The RattayAberham TABLE was disabled. These generated inputs are for local use.\n')

if __name__ == '__main__':
    main()
