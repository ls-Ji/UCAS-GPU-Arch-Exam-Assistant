from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import os,sys,threading,secrets,socket,hashlib,re,json,ctypes,subprocess,webbrowser
from urllib.parse import urlsplit,parse_qs
from pathlib import Path
import search,engine,providers,answers,choice_output,exam_pro,batch_exam
root=engine.root
host=engine.host
instance=''
app='gpu-local-course'
version=21
static={'/settings':('settings.html','text/html'),'/settings.js':('settings.js','text/javascript'),'/settings.css':('settings.css','text/css'),'/':('index.html','text/html'),'/main.js':('main.js','text/javascript'),'/exam_pro.js':('exam_pro.js','text/javascript'),'/style.css':('style.css','text/css'),'/calc.js':('calc.js','text/javascript'),'/sql-asm.js':('sql-asm.js','text/javascript'),'/katex/katex.min.js':('katex/katex.min.js','text/javascript'),'/katex/katex.min.css':('katex/katex.min.css','text/css')}
def question_context(q,c,shared='',**kwargs):
 if shared and hasattr(search,'context_shared'):
  return search.context_shared(q,shared,c,**kwargs)
 return search.context(q,c,**kwargs)

class Handler(BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def send(self,b,mime='application/json',status=200):
  if isinstance(b,dict):b=json.dumps(b,ensure_ascii=False).encode()
  self.send_response(status);self.send_header('Content-Type',mime+('; charset=utf-8' if mime.startswith(('text/','application/json')) else ''));self.send_header('Cache-Control','no-store')
  self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
  self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
 def do_GET(self):
  try:
   if self.headers.get('Host') not in [host+':'+str(self.server.server_port),'localhost:'+str(self.server.server_port)]:return self.send({},status=403)
   if self.headers.get('Origin','http://'+self.headers['Host'])!='http://'+self.headers['Host'] or self.headers.get('Sec-Fetch-Site')=='cross-site':return self.send({},status=403)
   url=urlsplit(self.path);path=url.path
   if self.command=='POST':
    n=int(self.headers.get('Content-Length',0))
    max_body=135000000 if path=='/api/batch/add_file' else 25000000
    if not 0<n<max_body or not self.headers.get('Content-Type','').startswith('application/json'):return self.send({},status=400)
    d=json.loads(self.rfile.read(n))
   else:d={k:v[0] for k,v in parse_qs(url.query).items()}
   if path=='/favicon.ico':return self.send(b'','image/x-icon',204)
   if path in static:
    f,m=static[path];return self.send((root/'app'/f).read_bytes(),m)
   if path.startswith('/katex/fonts/') and re.fullmatch(r'/katex/fonts/[A-Za-z0-9_-]+\.woff2',path):
    return self.send((root/'app'/path[1:]).read_bytes(),'font/woff2')
   if path=='/api/state':
    cfg=providers.current()
    return self.send(dict(version=version,online=cfg.online_ready,cliProvider=cfg.cli_provider,antigravity=cfg.has_antigravity,codex=cfg.has_codex,deepseek=cfg.has_deepseek,priority=cfg.priority_order,size=engine.size,ready=bool(engine.proc and engine.proc.poll() is None)))
   if path=='/api/info':
    cfg=providers.current()
    return self.send(dict(app=app,instance=instance,version=version,size=engine.size,online=cfg.online_ready,cliProvider=cfg.cli_provider,antigravity=cfg.has_antigravity,codex=cfg.has_codex,deepseek=cfg.has_deepseek,priority=cfg.priority_order,ready=bool(engine.proc and engine.proc.poll()==None),model=engine.weights.is_file(),meta=search.meta))
   if path.startswith('/media/') and re.fullmatch(r'/media/(?:[0-9]{2}-[0-9]{3}|d[12]-[0-9]+|slide_[0-9]{4})\.jpg',path):
    fname=path.split('/')[-1]
    img_p=(root/'slides_26fall'/'images'/fname) if fname.startswith('slide_') else (root/path[1:])
    if not img_p.is_file():return self.send({},status=404)
    return self.send(img_p.read_bytes(),'image/jpeg')
   if path.startswith('/videos/') and re.fullmatch(r'/videos/[1-7]\.mp4',path):
    return self.video(root/path[1:])
   if path=='/api/exam_status':return self.send(exam_pro.status_payload())
   if path=='/api/templates':return self.send(dict(items=exam_pro.search_templates(d.get('q',''))))
   if path=='/api/past_match':return self.send(dict(matches=exam_pro.match_past_exam(d.get('q',''),search)))
   if path=='/api/exam_profile' and self.command=='POST':return self.send(exam_pro.set_selected_profile(d.get('profile','')))
   if path=='/api/ocr' and self.command=='POST':return self.send(dict(ok=True,text=exam_pro.run_vision_ocr(d.get('image',''))))
   if path=='/api/batch/page_img' and self.command=='GET':
    try:
     return self.send(batch_exam.get_page_image_bytes(d.get('batch_id',''),d.get('file','')),'image/jpeg')
    except FileNotFoundError:
     return self.send({},status=404)
   if path=='/api/batch/status' and self.command=='GET':
    return self.send(answers.batch_snapshot(d.get('batch_id','')))
   if path=='/api/batch/init' and self.command=='POST':
    return self.send(batch_exam.create_session())
   if path=='/api/batch/add_file' and self.command=='POST':
    return self.send(batch_exam.add_files_to_session(d.get('batch_id',''),d.get('files') or []))
   if path=='/api/batch/delete_page' and self.command=='POST':
    return self.send(batch_exam.delete_page(d.get('batch_id',''),int(d.get('page_num',0))))
   if path=='/api/batch/parse' and self.command=='POST':
    raw_txt=str(d.get('raw_text','')).strip()
    if raw_txt:
     return self.send(batch_exam.parse_exam_to_items(pages=None,raw_text=raw_txt,search_module=search))
    sess=batch_exam.get_session(d.get('batch_id',''))
    return self.send(batch_exam.parse_exam_to_items(pages=sess.get('pages') or [],search_module=search))
   if path=='/api/batch/prioritize' and self.command=='POST':
    return self.send(answers.prioritize(str(d.get('id','')),str(d.get('batch_id',''))))
   if path=='/api/batch/cancel' and self.command=='POST':
    return self.send(answers.cancel_batch(str(d.get('batch_id',''))))
   if path=='/api/batch/rerun_one' and self.command=='POST':
    return self.send(answers.rerun_in_place(str(d.get('id','')),str(d.get('profile','INKLING_MED')),unlimit_tokens=bool(d.get('unlimit_tokens',True))))
   if path=='/api/batch/rerun_limited' and self.command=='POST':
    return self.send(answers.rerun_batch_limited(str(d.get('batch_id','')),str(d.get('profile','INKLING_MED')),unlimit_tokens=bool(d.get('unlimit_tokens',True))))
   if path=='/api/rerun' and self.command=='POST':
    return self.send(answers.rerun_in_place(str(d.get('id','')),str(d.get('profile','INKLING_MED')),unlimit_tokens=bool(d.get('unlimit_tokens',True))))
   if path=='/api/batch/submit' and self.command=='POST':
    items_in=[x for x in (d.get('questions') or []) if isinstance(x,dict) and x.get('enabled',True) is not False and str(x.get('text','')).strip()]
    if not items_in:raise ValueError('请至少勾选一道需要解答的题目。')
    if len(items_in)>160:raise ValueError('单批最多提交 160 道题，请分批提交。')
    src_batch_id=str(d.get('batch_id','')).strip()
    profile=str(d.get('profile','')).strip()
    force_llm=bool(d.get('force_llm'))
    group_map={str(g.get('group_id','')):str(g.get('code','')).strip() for g in (d.get('groups') or []) if isinstance(g,dict) and g.get('group_id')}
    run_batch_id='b_'+secrets.token_hex(8)
    selection=providers.offline_settings()
    for idx_q,it in enumerate(items_in,start=1):
     q_txt=str(it.get('text','')).strip()
     gid=str(it.get('group_id','')).strip()
     sh_ctx=group_map.get(gid,'')
     attach_img=bool(it.get('attach_page_image'))
     prim_page=int(it.get('primary_page') or (it['pages'][0] if it.get('pages') else 1))
     img_data=batch_exam.get_page_data_url(src_batch_id,prim_page) if (attach_img and src_batch_id) else ''
     q_label=str(it.get('label') or idx_q).strip()
     pg_list=it.get('pages') or ([prim_page] if prim_page else [])
     pg_str=('P'+str(pg_list[0])) if len(pg_list)==1 else (f"P{pg_list[0]}-P{pg_list[-1]}" if pg_list else '')
     past_obj=it.get('past_match')
     if not past_obj:
      pms=exam_pro.match_past_exam(q_txt,search)
      past_obj=pms[0] if pms else None
     past_json=json.dumps(past_obj,ensure_ascii=False) if past_obj else ''
     force=force_llm or bool(sh_ctx) or bool(img_data) or choice_output.explicit_coding(q_txt)
     ctx=question_context(q_txt,0,sh_ctx,brief=False,max_refs=10)
     if sh_ctx:ctx['shared_ctx']=sh_ctx
     if img_data:ctx['image_data']=img_data
     if profile:ctx['profile']=profile
     if not ctx.get('context'):ctx['context']='未检索到直接依据，请标明不确定。'
     if ctx.get('rule') and not force:
      answers.add_direct_done(q_txt,ctx['rule'],ctx,chapter=0,batch_id=run_batch_id,q_label=q_label,pages=pg_str,past_hint=past_json)
     else:
      answers.add(q_txt,ctx,chapter=0,selection=selection,batch_id=run_batch_id,q_label=q_label,pages=pg_str,past_hint=past_json)
    return self.send(answers.batch_snapshot(run_batch_id))
   if path=='/api/search':
    res=search.query(d)
    if d.get('q','').strip() and int(d.get('offset',0))==0:
     res['past_matches']=exam_pro.match_past_exam(d.get('q',''),search)
    return self.send(res)
   if path=='/api/item':
    v=search.records[d['id']]
    return self.send({**v,'related':[search.clipped(search.records[k]) for k in v.get('links',[])]})
   if path=='/api/context':return self.send(question_context(d['q'],int(d.get('c',0)),str(d.get('shared_ctx','')).strip()))
   if path=='/api/tasks' and self.command=='GET':return self.send(answers.snapshot(d.get('id','')))
   if path in ('/api/settings','/api/forget','/api/models','/api/antigravity/test','/api/antigravity/models','/api/codex/test','/api/codex/models'):
    if path=='/api/settings' and self.command=='GET':return self.send(providers.current().public(check_auth=d.get('auth')=='1'))
    if self.command!='POST':return self.send({},status=405)
    if path=='/api/models':return self.send(dict(models=providers.models(d)))
    if path=='/api/antigravity/models':
     items=providers.antigravity_client.list_models_detailed()
     return self.send(dict(models=[x['id'] for x in items],items=items))
    if path=='/api/antigravity/test':return self.send(dict(ok=True,reply=providers.test_antigravity(d)))
    if path=='/api/codex/models':return self.send(dict(models=providers.codex_models()))
    if path=='/api/codex/test':return self.send(dict(ok=True,reply=providers.test_codex(d)))
    return self.send(providers.clear(d.get('provider')) if path=='/api/forget' else providers.configure(d))
   if self.command=='POST':
    if path=='/api/stop':
     self.send(dict(ok=True));threading.Thread(target=self.server.shutdown).start();return
    if path=='/api/select':return self.send(engine.select(d.get('size','')))
    if path=='/api/cancel':return self.send(answers.cancel(d.get('id','')))
    if path=='/api/tasks':
     q=d.get('q','').strip();c=int(d.get('c',0));shared_ctx=str(d.get('shared_ctx','')).strip()
     image_data=str(d.get('image_data','')).strip();profile=str(d.get('profile','')).strip()
     if not q and image_data:q='请阅读附图中的题目、图表或代码并给出准确解答。'
     if not q:raise ValueError('请输入题目。')
     # Choose per submission. In exam offline mode, never perform online probes.
     selection=providers.offline_settings()
     style=d.get('detail','auto' if 'brief' not in d else ('brief' if d['brief'] is True else 'normal'))
     if style not in ('auto','brief','normal'):raise ValueError('未知解答长度，请重新打开设置。')
     force=d.get('force') is True or bool(shared_ctx) or bool(image_data) or choice_output.explicit_coding(q)
     online_ok=False
     short=not force and style=='brief'
     ctx=question_context(q,c,shared_ctx,brief=short,max_refs=10)
     if shared_ctx:ctx['shared_ctx']=shared_ctx
     if image_data:ctx['image_data']=image_data
     if profile:ctx['profile']=profile
     if d.get('unlimit_tokens'):ctx['unlimit_tokens']=True
     if ctx['rule'] and not force:
      return self.send(dict(direct=ctx['rule']))
     if not ctx['context']:ctx['context']='未检索到直接依据，请标明不确定。'
     if online_ok and style=='auto' and ctx['spec'] and not force:
      is_multi=bool(ctx['spec'].get('multi'))
      local=search.context(q,c,brief=False,max_refs=10 if is_multi else 8)
      if not local['context']:local['context']=ctx['context']
      ctx['fallback']=local
     return self.send(answers.add(q,ctx,c,selection))
    if path=='/api/unload':
     if engine.lock.locked():raise ValueError('尚有题目在生成，请先停止任务。')
     engine.close();return self.send(dict(ok=True))
   return self.send({},status=404)
  except (BrokenPipeError,ConnectionAbortedError,ConnectionResetError):pass
  except (ValueError,RuntimeError) as exc:self.send(dict(error=str(exc)[:160]),status=400)
  except Exception:self.send(dict(error='读取失败，请确认已完整解压。'),status=400)
 do_POST=do_GET
 def video(self,f):
  length=f.stat().st_size;a,b=0,length-1
  hdr=self.headers.get('Range')
  if hdr:
   match=re.fullmatch(r'bytes=(\d*)-(\d*)',hdr)
   if not match:return self.send({},status=416)
   if match[1]:
    a=int(match[1])
    if match[2]:b=min(b,int(match[2]))
   elif match[2]:a=max(0,length-int(match[2]))
   if a>b:return self.send({},status=416)
  self.send_response(206 if hdr else 200)
  self.send_header('Content-Type','video/mp4')
  self.send_header('Content-Length',str(b-a+1))
  self.send_header('Accept-Ranges','bytes')
  if hdr:self.send_header('Content-Range',f'bytes {a}-{b}/{length}')
  self.end_headers()
  with f.open('rb') as r:
   r.seek(a);left=b-a+1
   while left:
    buf=r.read(min(256*1024,left))
    if not buf:break
    self.wfile.write(buf);left-=len(buf)
class AppServer(ThreadingHTTPServer):
 allow_reuse_address=(sys.platform!='win32')
 def server_bind(self):
  if sys.platform=='win32' and hasattr(socket,'SO_EXCLUSIVEADDRUSE'):
   self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
  super().server_bind()

def open_page(p):
 if '--no-browser' in sys.argv:return
 url='http://%s:%s/'%(host,p)
 if sys.platform=='win32':os.startfile(url)
 elif sys.platform=='darwin':subprocess.Popen(['open',url],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 else:webbrowser.open(url)
def run():
 global instance
 providers.load_settings()
 instance=hashlib.sha256(os.path.normcase(str(root.resolve())).encode()).hexdigest()[:20]
 first=17640
 ports=[int(sys.argv[sys.argv.index('--port')+1])] if '--port' in sys.argv else range(first,first+10)
 available=[]
 for p in ports:
  try:
   with socket.socket() as sock:
    if sys.platform=='win32' and hasattr(socket,'SO_EXCLUSIVEADDRUSE'):
     sock.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
    try:sock.bind((host,p));busy=False
    except OSError:busy=True
   if not busy:
    available.append(p)
    continue
   data=engine.call(p,'/api/info',timeout=.7)
   if data.get('instance')==instance and data.get('version')==version:
    open_page(p)
    return
  except Exception:continue
 for p in available:
  try:server=AppServer((host,p),Handler)
  except OSError:continue
  try:
   db_file=(root/'data'/'knowledge.sqlite3') if (root/'data'/'knowledge.sqlite3').is_file() else (root/'knowledge.sqlite3')
   search.init(db_file)
   answers.restore_upgrade()
   open_page(p)
   server.serve_forever()
  finally:engine.close();server.server_close()
  return
 raise RuntimeError('本机端口已占用。')
def launch():
 try:run()
 except Exception as exc:
  if '--no-browser' in sys.argv:raise
  if sys.platform=='win32' and hasattr(ctypes,'windll'):
   ctypes.windll.user32.MessageBoxW(0,'请完整解压便携包。'+str(exc)[:180],'GPU 架构与编程',16)
  else:
   print('启动失败：'+str(exc),file=sys.stderr)
   raise
if __name__=='__main__':launch()
