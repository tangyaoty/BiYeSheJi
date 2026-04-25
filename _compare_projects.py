import pathlib, itertools
files=['drl_env.py','Model.py','算子.py','Main.py','drl_train.py']
root1=pathlib.Path(r'D:/desktop/毕设/DRL')
root2=pathlib.Path(r'D:/desktop/毕设/参数设置-DRL')
for file in files:
    p1=root1/file
    p2=root2/file
    print('===', file, '===')
    if not p1.exists() or not p2.exists():
        print('missing')
        continue
    diffs=[]
    with p1.open('r', encoding='utf-8', errors='replace') as f1, p2.open('r', encoding='utf-8', errors='replace') as f2:
        for i, (l1, l2) in enumerate(itertools.zip_longest(f1, f2, fillvalue='')):
            if l1 != l2:
                diffs.append((i+1, l1.rstrip(), l2.rstrip()))
    if not diffs:
        print('no differences')
    else:
        print('diff count', len(diffs))
        for line, l1, l2 in diffs[:50]:
            print('line', line)
            print('<', l1)
            print('>', l2)
        if len(diffs) > 50:
            print('... more differences ...')
    print()
