"""Explicit Ollama structured-output transport for read-only language audit.
No training, fallback, motion, or expected-answer access.
"""
import json, time
from urllib.request import Request, urlopen, build_opener, ProxyHandler
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

class TransportError(RuntimeError):
    pass

class OllamaClient:
    def __init__(self,endpoint,model,checks,timeout=90,request=None):
        u=urlsplit(endpoint)
        if u.scheme not in ('http','https') or not u.hostname or u.query or u.fragment or u.username or u.password or u.path not in ('','/'):
            raise TransportError('endpoint must be an Ollama server base URL, e.g. http://127.0.0.1:11435')
        self.endpoint=endpoint.rstrip('/');self.model=model;self.checks=checks;self.timeout=timeout
        self._request=request or self.request;self.receipts=[]
        self.opener=build_opener(ProxyHandler({})) if u.hostname in ('localhost','127.0.0.1','::1') else build_opener()
    def request(self,path,body=None):
        data=None if body is None else json.dumps(body,ensure_ascii=False).encode('utf-8')
        req=Request(self.endpoint+path,data=data,headers={'Content-Type':'application/json','Accept':'application/json'})
        try:
            with self.opener.open(req,timeout=self.timeout) as f: result=json.loads(f.read().decode('utf-8'))
        except HTTPError as e:
            raise TransportError(f'{path}: HTTP {e.code}: {e.read(1000).decode("utf-8",errors="replace")}') from e
        except (URLError,TimeoutError,OSError,ValueError) as e:
            raise TransportError(f'{path}: {type(e).__name__}: {e}') from e
        if not isinstance(result,dict) or result.get('error'):
            raise TransportError(f'{path}: invalid/error response {str(result)[:500]}')
        return result
    def digest(self):
        errors=[]
        for i in range(2):
            try:
                r=self._request('/api/tags');matches=[x for x in r.get('models',[]) if self.model in (x.get('name'),x.get('model'))]
                if len(matches)!=1 or not isinstance(matches[0].get('digest'),str) or not matches[0]['digest']:
                    raise TransportError(f'model {self.model!r} not uniquely listed by /api/tags')
                digest=matches[0]['digest'];self.checks.append(dict(ok=True,model=self.model,digest=digest));return digest
            except (TransportError, OSError, ValueError) as e:
                errors.append(str(e));self.checks.append(dict(ok=False,error=str(e)))
                if i==0:time.sleep(.3)
        raise TransportError('model identity check failed: '+'; '.join(errors))
    def generate(self,tag,messages,schema,budget):
        # Same model and user text; schema sent explicitly to Ollama /api/chat.
        payload=dict(model=self.model,messages=messages,stream=False,format=schema,options=dict(temperature=0,num_predict=budget))
        t=time.monotonic();receipt=dict(tag=tag,seconds=None,format='json_schema')
        try:
            response=self._request('/api/chat',payload)
            receipt.update(done=response.get('done'),done_reason=response.get('done_reason'),model=response.get('model'),eval_count=response.get('eval_count'))
            content=response.get('message',{}).get('content');receipt['content']=content
            if response.get('done') is not True or not isinstance(content,str):raise TransportError('incomplete /api/chat response')
            if response.get('done_reason')=='length':raise ValueError('model response reached token limit')
            result=json.loads(content)
            if not isinstance(result,dict):raise ValueError('model JSON is not an object')
            return result
        except Exception as e:
            receipt['error']=f'{type(e).__name__}: {e}';raise
        finally:
            receipt['seconds']=round(time.monotonic()-t,3);self.receipts.append(receipt)

def model_client(endpoint,model,checks,timeout=90):
    client=OllamaClient(endpoint,model,checks,timeout);return client,client.digest()

def self_test():
    seen=[]
    def fake(path,body=None):
        seen.append((path,body))
        if path=='/api/tags':return {'models':[{'name':'qwen:test','digest':'abc'}]}
        return {'model':'qwen:test','done':True,'done_reason':'stop','message':{'content':'{"status":"PLAN"}'}}
    c=OllamaClient('http://127.0.0.1:11435','qwen:test',[],request=fake)
    assert c.digest()=='abc'
    msg=[{'role':'user','content':'원문'}];schema={'type':'object'}
    assert c.generate('test',msg,schema,100)=={'status':'PLAN'}
    assert seen[-1][1]['messages']==msg and seen[-1][1]['format']==schema and seen[-1][1]['stream'] is False
    assert c.receipts[-1]['done'] is True
    c._request=lambda *args:{'done':True,'done_reason':'length','message':{'content':'{}'}}
    try:c.generate('test',msg,schema,100)
    except ValueError:pass
    else:raise AssertionError('truncated output accepted')
    assert 'error' in c.receipts[-1]
    print('[V30 TRANSPORT SELF TEST] schema sent, original text preserved, digest check, truncation rejection PASS; mock only')
