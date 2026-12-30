from dataset import *
digests=load('source_sha256')
assert len(digests)==len(set(digests.values()))==2101
for i,h in digests.items():
    assert hashlib.sha256(Path(f'photos/{i}.jpg').read_bytes()).hexdigest()==h,i
print('Verified',len(digests),'unique source hashes')
