# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""Download one LibriTTS archive, resuming and switching mirrors when a server fails.  python fetch_libritts.py <split> <folder>"""
import os, sys, time
import requests

split, folder = sys.argv[1:3]
MIRRORS = ['https://www.openslr.org', 'https://us.openslr.org', 'https://openslr.elda.org', 'https://openslr.trmal.net']
final, part = f'{folder}/{split}.tar.gz', f'{folder}/{split}.part'
if os.path.exists(final):
    sys.exit(0)
total, shown = None, time.time()
for attempt in range(40):
    url = f'{MIRRORS[attempt % len(MIRRORS)]}/resources/60/{split}.tar.gz'
    have = os.path.getsize(part) if os.path.exists(part) else 0
    try:
        with requests.get(url, headers={'Range': f'bytes={have}-', 'User-Agent': 'python-requests'}, stream=True, timeout=(15, 60)) as r:
            if have and r.status_code == 200:  # this server cannot resume, so start over
                have = 0
            r.raise_for_status()
            size = int(r.headers['Content-Range'].split('/')[-1]) if 'Content-Range' in r.headers else int(r.headers['Content-Length'])
            assert size > 10**8 and total in (None, size), f'unexpected size {size}'
            total = size
            with open(part, 'ab' if have else 'wb') as f:
                for block in r.iter_content(1 << 20):
                    f.write(block)
                    have += len(block)
                    if time.time() - shown > 60:
                        shown = time.time()
                        print(f'{split}: {have / 1e9:.1f} of {total / 1e9:.1f} GB', flush=True)
        if have == total:
            os.rename(part, final)
            print(f'{split}: done, {total / 1e9:.2f} GB', flush=True)
            sys.exit(0)
        print(f'{split}: connection ended at {have} of {total} bytes, continuing', flush=True)
    except Exception as e:
        print(f'{split}: {url} failed: {type(e).__name__}: {e}', flush=True)
        time.sleep(min(30, 2 + attempt))
sys.exit(f'{split}: every mirror failed')
