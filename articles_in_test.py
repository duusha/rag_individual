import json
seen = {}
order = []
for line in open('chunks.jsonl'):
    r = json.loads(line)
    aid = r['article_id']
    if aid not in seen:
        seen[aid] = {'title': r['title'], 'n': 0, 'preview': r['chunk'][:160], 'url': r['url']}
        order.append(aid)
    seen[aid]['n'] += 1
    # stop once we've covered the ~200 chunks that are in the index
    if sum(v['n'] for v in seen.values()) >= 200 and r['chunk_index'] == 0:
        pass

count = 0
for aid in order:
    info = seen[aid]
    count += info['n']
    print(f"[{aid}] ({info['n']} chunks) {info['title']}")
    print(f"    {info['preview']!r}")
    if count >= 200:
        break
