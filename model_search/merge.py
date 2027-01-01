"""Merge the four result zips and redo all checks across the four limits. usage: python -I merge.py zip1 zip2 zip3 zip4"""
import sys, os, zipfile, glob, shutil, tempfile
here=os.path.dirname(os.path.abspath(__file__)); tmp=tempfile.mkdtemp(); os.makedirs(tmp+'/out')
for z in sys.argv[1:]:
    with zipfile.ZipFile(z) as f:
        for n in f.namelist():
            if n.startswith('out/prog_'): open(f'{tmp}/{n}','wb').write(f.read(n))
for n in ('fit.py','search.py','previous.csv','dataset.csv'): shutil.copy(f'{here}/{n}',tmp)
sys.path.insert(0,tmp); sys.argv=['x',tmp+'/dataset.csv','1']
import search; search.collect(816); print('output in',tmp+'/out')
