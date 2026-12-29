"""Run-scoped knowledge records. SQLite stores the questions and replies in RAM only.

Supports both single-question interactive queries and 30+ page full-exam batch queues
(up to 200 isolated single-question tasks, O(1) priority jump-to-front, batch cancel,
instant deterministic rule recording, and 1-click Medium-thinking re-run).
"""
import collections
import json
import re
import secrets
import sqlite3
import threading
import time
import unicodedata
import antigravity_client, codex_client, engine, providers

MAX_ACTIVE_TASKS = 200

guard = threading.RLock()
work_cond = threading.Condition(guard)
work_deque = collections.deque()
task_contexts = {}  # task_key -> original ctx dict (for 1-click Medium thinking re-run)

db = sqlite3.connect(':memory:', check_same_thread=False, isolation_level=None)
db.row_factory = sqlite3.Row
db.executescript("""
PRAGMA temp_store=MEMORY;
CREATE TABLE replies(
 sequence INTEGER PRIMARY KEY,
 task TEXT UNIQUE NOT NULL,
 record_id INTEGER UNIQUE NOT NULL,
 title TEXT NOT NULL,
 body TEXT NOT NULL DEFAULT '',
 state TEXT NOT NULL,
 sources TEXT NOT NULL,
 chapter INTEGER NOT NULL,
 route TEXT NOT NULL DEFAULT '',
 started REAL DEFAULT 0,
 seconds REAL DEFAULT 0,
 batch_id TEXT NOT NULL DEFAULT '',
 q_label TEXT NOT NULL DEFAULT '',
 pages TEXT NOT NULL DEFAULT '',
 past_hint TEXT NOT NULL DEFAULT '',
 token_limited INTEGER NOT NULL DEFAULT 0
);
""")
busy = ('waiting', 'running')

_FINAL_PICK_RE = re.compile(r"(?:^|\n)最终答案[ \t：:*]*([A-H]+|待核对)[ \t。.*]*$")


class Cancelled(Exception):
    pass


def normalize(text):
    return ''.join(unicodedata.normalize('NFKC', text).casefold().split())


def extract_short_pick(body: str, state: str) -> str:
    if state != 'done' or not body:
        return ''
    txt = body.strip()
    m = _FINAL_PICK_RE.search(txt)
    if m:
        return m.group(1)
    m2 = re.findall(r"最终答案[ \t：:*]*([A-H]{1,6})\b", txt)
    if m2:
        return m2[-1]
    return '主观/代码'


def as_record(row):
    return dict(
        id=row['record_id'], kind='答', title=row['title'], body=row['body'],
        c=row['chapter'], p='', status='本次问答', preview=0, notes='', caption='', ocr='',
        choices=[], keywords='', meta=dict(
            task=row['task'], state=row['state'], sources=json.loads(row['sources']),
            batch_id=row['batch_id'], q_label=row['q_label'], pages=row['pages'],
        ),
    )


def item(record_id):
    with guard:
        row = db.execute("SELECT * FROM replies WHERE record_id=?", (record_id,)).fetchone()
        if row is None:
            raise ValueError('本次问答已结束，请重新查询。')
        return as_record(row)


def matches(d):
    if d.get('kind', '') not in ('', '答'):
        return []
    query = d.get('q', '').strip()
    q = normalize(query)
    keys = [normalize(w) for w in query.split()]
    chapter = int(d.get('c', -1))
    exact = []
    title = []
    body = []
    with guard:
        rows = db.execute("SELECT * FROM replies WHERE state IN ('waiting','running','done') ORDER BY sequence DESC").fetchall()
    for row in rows:
        if chapter >= 0 and row['chapter'] != chapter and not any(x.get('c') == chapter for x in json.loads(row['sources'])):
            continue
        t = normalize(row['title'])
        if not q or q == t:
            exact.append(as_record(row))
        elif q in t or all(k in t for k in keys):
            title.append(as_record(row))
        else:
            b = normalize(row['body'])
            if q in b or all(k in t or k in b for k in keys):
                body.append(as_record(row))
    return exact + title + body


def snapshot(selected=''):
    with guard:
        row = db.execute('SELECT * FROM replies WHERE task=?', (selected,)).fetchone()
        if row is None:
            row = db.execute('SELECT * FROM replies ORDER BY sequence DESC LIMIT 1').fetchone()
        if row is None:
            return dict(history=[], item=None)
        recent = db.execute(
            'SELECT task id,title q,state,record_id recordId,body answer,batch_id batchId,q_label qLabel,token_limited tokenLimited '
            'FROM replies ORDER BY sequence DESC LIMIT 250'
        )
        info = dict(
            id=row['task'], recordId=row['record_id'], q=row['title'], state=row['state'],
            route=row['route'], answer=row['body'], seconds=row['seconds'],
            sources=json.loads(row['sources']), batchId=row['batch_id'],
            qLabel=row['q_label'], pages=row['pages'],
            tokenLimited=bool(row['token_limited']),
        )
        if row['state'] == 'running':
            info['seconds'] = round(time.monotonic() - row['started'], 1)
        if row['state'] == 'failed':
            info['error'] = '本次解答未完成，请重试或查看课件依据。'
        return dict(history=[dict(r) for r in recent], item=info)


def batch_snapshot(batch_id: str) -> dict:
    if not batch_id:
        return dict(batch_id='', total=0, done=0, running=0, waiting=0, failed=0, cancelled=0, token_limited=0, items=[])
    with guard:
        rows = db.execute(
            "SELECT task,record_id,title,body,state,route,started,seconds,q_label,pages,past_hint,token_limited "
            "FROM replies WHERE batch_id=? ORDER BY sequence ASC",
            (batch_id,),
        ).fetchall()
        counts = {'done': 0, 'running': 0, 'waiting': 0, 'failed': 0, 'cancelled': 0}
        limited_cnt = 0
        items = []
        now = time.monotonic()
        for idx, r in enumerate(rows, start=1):
            st = r['state']
            if st in counts:
                counts[st] += 1
            is_lim = bool(r['token_limited'])
            if st == 'done' and is_lim:
                limited_cnt += 1
            sec = round(now - r['started'], 1) if st == 'running' else r['seconds']
            past_obj = None
            if r['past_hint']:
                try:
                    past_obj = json.loads(r['past_hint'])
                except Exception:
                    past_obj = None
            items.append({
                'seq': idx,
                'id': r['task'],
                'recordId': r['record_id'],
                'label': r['q_label'] or str(idx),
                'pages': r['pages'],
                'q': r['title'],
                'qPreview': ' '.join(r['title'].split())[:96],
                'state': st,
                'route': r['route'],
                'pick': extract_short_pick(r['body'], st),
                'seconds': sec,
                'past': past_obj,
                'tokenLimited': is_lim,
            })
        return {
            'batch_id': batch_id,
            'total': len(items),
            'token_limited': limited_cnt,
            **counts,
            'items': items,
        }


def add(
    q,
    ctx,
    chapter=-1,
    selection=None,
    batch_id: str = '',
    q_label: str = '',
    pages: str = '',
    past_hint: str = '',
    priority: bool = False,
):
    if not ctx['context']:
        raise ValueError("未找到可用资料，请缩短题干。")
    sources = json.dumps(ctx['sources'], ensure_ascii=False)
    with work_cond:
        active = db.execute("SELECT * FROM replies WHERE state IN ('waiting','running')").fetchall()
        if not batch_id:
            for row in active:
                if not row['batch_id'] and row['title'] == q and row['sources'] == sources and row['chapter'] == chapter:
                    return snapshot(row['task'])
        if len(active) >= MAX_ACTIVE_TASKS:
            raise ValueError(f'队列中已有 {MAX_ACTIVE_TASKS} 道题待处理，请等待部分完成后再提交。')
        key = secrets.token_hex(12)
        rid = -(secrets.randbits(51) + 1)
        db.execute(
            "INSERT INTO replies(task,record_id,title,state,sources,chapter,batch_id,q_label,pages,past_hint) "
            "VALUES(?,?,?,'waiting',?,?,?,?,?,?)",
            (key, rid, q, sources, chapter, batch_id, q_label, pages, past_hint),
        )
        ctx_copy = dict(ctx)
        task_contexts[key] = ctx_copy
        job = (key, ctx_copy, selection or providers.current())
        if priority:
            work_deque.appendleft(job)
        else:
            work_deque.append(job)
        work_cond.notify()
        return snapshot(key)


def add_direct_done(
    q: str,
    rule: dict,
    ctx: dict,
    chapter: int = -1,
    batch_id: str = '',
    q_label: str = '',
    pages: str = '',
    past_hint: str = '',
) -> str:
    """Record a 0.0s deterministic Python verifier hit directly into the batch answer table."""
    sources = json.dumps(ctx.get('sources') or [], ensure_ascii=False)
    mode_title = rule.get('mode') or '本机确定性公式/代码验算'
    ans_body = f"【{mode_title}】\n{rule.get('answer', '')}".strip()
    if rule.get('pick') and not _FINAL_PICK_RE.search(ans_body):
        ans_body += f"\n最终答案 {rule['pick']}"
    with guard:
        key = secrets.token_hex(12)
        rid = -(secrets.randbits(51) + 1)
        db.execute(
            "INSERT INTO replies(task,record_id,title,body,state,sources,chapter,route,seconds,batch_id,q_label,pages,past_hint) "
            "VALUES(?,?,?,?,'done',?,?,'direct_rule',0.0,?,?,?,?)",
            (key, rid, q, ans_body, sources, chapter, batch_id, q_label, pages, past_hint),
        )
        task_contexts[key] = dict(ctx)
        return key


def prioritize(key: str, batch_id: str = '') -> dict:
    """Move a waiting task to the front of the worker deque so it executes immediately next."""
    with work_cond:
        found = None
        rest = collections.deque()
        while work_deque:
            job = work_deque.popleft()
            if job[0] == key and found is None:
                found = job
            else:
                rest.append(job)
        if found is not None:
            rest.appendleft(found)
        work_deque.extend(rest)
    return batch_snapshot(batch_id) if batch_id else snapshot(key)


def rerun_in_place(key: str, profile: str = 'INKLING_MED', unlimit_tokens: bool = True, selection=None) -> dict:
    """Re-run an existing single or batch item (e.g. Pass-2 unlocked 8K tokens or Medium thinking) at top priority."""
    with work_cond:
        row = db.execute("SELECT * FROM replies WHERE task=?", (key,)).fetchone()
        if not row:
            raise ValueError("未找到该题目记录。")
        if row['state'] in busy:
            raise ValueError("该题正在处理中，请稍候或先取消。")
        orig_ctx = dict(task_contexts.get(key) or {})
        if not orig_ctx.get('context'):
            raise ValueError("该题原始检索上下文已释放，请点开题目后重新提交。")
        if profile:
            orig_ctx['profile'] = profile
        orig_ctx['unlimit_tokens'] = bool(unlimit_tokens)
        task_contexts[key] = orig_ctx
        db.execute(
            "UPDATE replies SET state='waiting', body='', route='', started=0, seconds=0, token_limited=0 WHERE task=?",
            (key,),
        )
        work_deque.appendleft((key, orig_ctx, selection or providers.offline_settings()))
        work_cond.notify()
        bid = row['batch_id']
    return batch_snapshot(bid) if bid else snapshot(key)


def rerun_batch_limited(batch_id: str, profile: str = 'INKLING_MED', unlimit_tokens: bool = True, selection=None) -> dict:
    """Enqueue all token-limited (or failed/unresolved) items in a batch for Pass-2 unlocked rerun."""
    if not batch_id:
        raise ValueError("缺少批量任务编号。")
    with work_cond:
        rows = db.execute(
            "SELECT task,state,body,token_limited FROM replies WHERE batch_id=? ORDER BY sequence ASC",
            (batch_id,),
        ).fetchall()
        targets = []
        for r in rows:
            if r['state'] in busy:
                continue
            if r['token_limited'] or r['state'] == 'failed' or (r['body'] or '').rstrip().endswith('最终答案 待核对'):
                orig_ctx = dict(task_contexts.get(r['task']) or {})
                if orig_ctx.get('context'):
                    if profile:
                        orig_ctx['profile'] = profile
                    orig_ctx['unlimit_tokens'] = bool(unlimit_tokens)
                    task_contexts[r['task']] = orig_ctx
                    targets.append((r['task'], orig_ctx))
        if not targets:
            raise ValueError("当前批次没有触及 Token 上限或待核对的题目。")
        sel = selection or providers.offline_settings()
        for tkey, _ in targets:
            db.execute(
                "UPDATE replies SET state='waiting', body='', route='', started=0, seconds=0, token_limited=0 WHERE task=?",
                (tkey,),
            )
        for tkey, tctx in reversed(targets):
            work_deque.appendleft((tkey, tctx, sel))
        work_cond.notify()
    return batch_snapshot(batch_id)


def _abort_running_engine(route: str):
    if route in ('offline', 'fallback', 'qwen4b', 'qwen4b_fallback'):
        engine.close()
    elif route == 'antigravity':
        antigravity_client.cancel_active()
    elif route == 'codex':
        codex_client.cancel_active()


def cancel(key):
    with work_cond:
        row = db.execute("SELECT * FROM replies WHERE task=?", (key,)).fetchone()
        if row and row['state'] in busy:
            was_running = row['state'] == 'running'
            route = row['route']
            db.execute("UPDATE replies SET state='cancelled',body='' WHERE task=?", (key,))
            if not was_running:
                kept = collections.deque(j for j in work_deque if j[0] != key)
                work_deque.clear()
                work_deque.extend(kept)
            else:
                _abort_running_engine(route)
        return snapshot(key)


def cancel_batch(batch_id: str) -> dict:
    """Cancel all waiting (and currently running) tasks belonging to a batch."""
    if not batch_id:
        raise ValueError("缺少批量任务编号。")
    running_routes = []
    with work_cond:
        rows = db.execute(
            "SELECT task,state,route FROM replies WHERE batch_id=? AND state IN ('waiting','running')",
            (batch_id,),
        ).fetchall()
        cancel_keys = {r['task'] for r in rows}
        for r in rows:
            if r['state'] == 'running':
                running_routes.append(r['route'])
        if cancel_keys:
            db.execute(
                "UPDATE replies SET state='cancelled', body=CASE WHEN state='waiting' THEN '' ELSE body END "
                "WHERE batch_id=? AND state IN ('waiting','running')",
                (batch_id,),
            )
            kept = collections.deque(j for j in work_deque if j[0] not in cancel_keys)
            work_deque.clear()
            work_deque.extend(kept)
    for rt in running_routes:
        _abort_running_engine(rt)
    return batch_snapshot(batch_id)


def process(key, ctx, selection):
    start = time.monotonic()
    with guard:
        row = db.execute("SELECT title FROM replies WHERE task=? AND state='waiting'", (key,)).fetchone()
        if not row:
            return
        db.execute("UPDATE replies SET state='running', started=?, token_limited=0 WHERE task=?", (start, key))

    def update(event):
        with guard:
            st_row = db.execute('SELECT state FROM replies WHERE task=?', (key,)).fetchone()
            if not st_row or st_row[0] != 'running':
                raise Cancelled()
            if 'sources' in event:
                db.execute("UPDATE replies SET sources=? WHERE task=?", (json.dumps(event['sources'], ensure_ascii=False), key))
            if event.get('route'):
                db.execute("UPDATE replies SET route=?,body='' WHERE task=?", (event['route'], key))
            if 'token_limited' in event:
                db.execute("UPDATE replies SET token_limited=? WHERE task=?", (int(bool(event['token_limited'])), key))
            if 'partial' in event:
                db.execute("UPDATE replies SET body=? WHERE task=?", (event['partial'], key))

    try:
        d = {
            k: ctx[k]
            for k in ('directive', 'brief', 'spec', 'fallback', 'gemm', 'shared_ctx', 'image_data', 'profile', 'unlimit_tokens')
            if k in ctx
        }
        conf = selection if selection == providers.current() else providers.offline_settings()
        result = engine.generate(d, row['title'], ctx['context'], update, conf=conf)
        with guard:
            db.execute(
                "UPDATE replies SET state='done', body=?,route=?,seconds=?,token_limited=? WHERE task=? AND state='running'",
                (result, d['route'], round(time.monotonic() - start, 1), int(bool(d.get('token_limited'))), key),
            )
    except Cancelled:
        pass
    except Exception as exc:
        msg = str(exc)[:150] if isinstance(exc, (ValueError, RuntimeError)) else '请检查可用内存、模型或题目长度。'
        with guard:
            db.execute("UPDATE replies SET state='failed',body=? WHERE task=? AND state='running'", (msg, key))


def worker():
    while True:
        with work_cond:
            while not work_deque:
                work_cond.wait()
            job = work_deque.popleft()
        try:
            process(*job)
        finally:
            del job


threading.Thread(target=worker, daemon=True, name='answers').start()


def restore_upgrade():
    """Accept a one-time in-memory handover from the local Windows updater."""
    import os
    name = os.environ.pop('GPU_COURSE_TRANSFER', '')
    if not re.fullmatch(r'gpu-course-[a-f0-9]{32}', name):
        return
    import mmap
    with mmap.mmap(-1, 8 * 1024 * 1024, tagname=name, access=mmap.ACCESS_READ) as transfer:
        length = int.from_bytes(transfer.read(4), 'little')
        if not 0 < length <= len(transfer) - 4:
            raise ValueError('无法读取本次问答。')
        rows = json.loads(transfer.read(length))
    if not isinstance(rows, list) or len(rows) > 100:
        raise ValueError('本次问答过多。')
    entries = []
    for v in reversed(rows):
        if v['state'] not in ('done', 'cancelled', 'failed') or not re.fullmatch(r'[a-f0-9]{24}', v['id']):
            raise ValueError('有未完成的任务。')
        entries.append((
            v['id'], v['recordId'], v['q'], v['answer'], v['state'],
            json.dumps(v['sources'], ensure_ascii=False), v.get('chapter', 0), v['route'], v['seconds'],
        ))
    with guard:
        db.executemany(
            'INSERT INTO replies(task,record_id,title,body,state,sources,chapter,route,seconds) VALUES(?,?,?,?,?,?,?,?,?)',
            entries,
        )
