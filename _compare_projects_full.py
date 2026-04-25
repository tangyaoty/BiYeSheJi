import pathlib, difflib
root1=pathlib.Path(r'D:/desktop/毕设/DRL')
root2=pathlib.Path(r'D:/desktop/毕设/参数设置-DRL')
for file in ['drl_env.py','drl_train.py']:
    p1 = root1 / file
    p2 = root2 / file
    print('===', file, '===')
    lines1 = p1.read_text(encoding='utf-8', errors='replace').splitlines(keepends=True)
    lines2 = p2.read_text(encoding='utf-8', errors='replace').splitlines(keepends=True)
    diff = list(difflib.unified_diff(lines1, lines2, fromfile=str(p1), tofile=str(p2), n=5))
    print('total diff hunks:', sum(1 for line in diff if line.startswith('@@')))
    for line in diff[:200]:
        print(line.rstrip())
    if len(diff) > 200:
        print('... (truncated) ...')
    print()
