# Part of live-weights (5d0d551), cut to what this tool uses. https://github.com/Aero-by-AI/live-weights
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

import live_weights as pv
import tabs
AQUI = os.path.dirname(os.path.abspath(__file__))
LISTA = {'quando': 0, 'itens': []}


def _pastas():
    """The folders with GGUF files: PESOS_MODELS, then trace/pastas.json (a list), then ~/models."""
    if os.environ.get('PESOS_MODELS'):
        return [p for p in os.environ['PESOS_MODELS'].split(os.pathsep) if p]
    try:
        return json.load(open(os.path.join(AQUI, 'trace', 'pastas.json'), encoding='utf-8'))
    except (OSError, ValueError):
        return [os.path.expanduser('~/models')]


def _modelos():
    """GGUF files in the folders listed in trace/pastas.json. Left out: image projectors, drafts, embeddings and skeleton pieces."""
    if time.time() - LISTA['quando'] > 60:
        it = {}
        for p in _pastas():
            for a in glob.glob(os.path.join(p, '**', '*.gguf'), recursive=True):
                n = os.path.basename(a)
                m = re.match(r'(.*)-(\d{5})-of-(\d{5})\.gguf$', n)
                if re.search(r'mmproj|mtp-|draft|dflash|embed|rerank|bge-|nofullattn', n, re.I) or m and m.group(2) != '00001':
                    continue
                tam = sum(os.stat(x).st_size for x in (glob.glob(glob.escape(a[:a.rindex('-00001-of-')]) + '-*.gguf') if m else [a]))
                it[a] = {'id': a, 'nome': m.group(1) if m else n[:-5], 'gb': round(tam / 1e9, 1), 'tam': tam}
        LISTA.update(quando=time.time(), itens=sorted(it.values(), key=lambda x: x['tam']))
    return LISTA['itens']


# ===== method_tools =====
MT_NOMES = ('tensor_map', 'word_set', 'coord_tokens', 'effect_test', 'edit_pair', 'edit_bisect')
MT_JOB = {f: {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''} for f in MT_NOMES}


def _mt_passo(f, texto, feitos=None, de=None):
    MT_JOB[f]['passo'] = texto
    if de:
        MT_JOB[f]['pct'] = min(99, round(100 * feitos / de))


def _mt_processo(f, funcao, *args):
    """One large reading at a time, shared with those of Model inspection. Returns the last line."""
    J = tabs.model_inspection_JOB
    p = subprocess.Popen([*(['nice', '-n', '19'] if shutil.which('nice') else []), sys.executable, '-B', '-c', f'import sys, model_tabs; model_tabs.{funcao}(*sys.argv[1:])', *map(str, args)],
                         cwd=os.path.dirname(os.path.abspath(__file__)), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                         env=dict(os.environ, OMP_NUM_THREADS='6', OPENBLAS_NUM_THREADS='6', PYTHONIOENCODING='utf-8'))
    J['proc'] = p
    if J['parou']:
        p.terminate()
    ultima = ''
    for l in p.stdout:
        m = re.fullmatch(r'passo (\d+) (\d+)\s*', l)
        if m:
            _mt_passo(f, MT_JOB[f]['passo'], int(m.group(1)), int(m.group(2)))
        elif l.strip():
            ultima = l.strip()
    if p.wait():
        pv.fim('Parado.' if J['parou'] else ultima[:400] or f'código {p.returncode}')
    return ultima


def _mt_leitura(f, nome, roda, passo):
    """Like pv.iniciar, without the weights reservation: it only reads the file."""
    tabs._insp_pega('vizinhas', nome, 0)

    def vai():
        try:
            roda()
            MT_JOB[f]['fim'] = time.strftime('%H:%M:%S')
        except (Exception, SystemExit) as e:
            MT_JOB[f]['erro'] = getattr(e, 'msg', None) or f'{type(e).__name__}: {e}'
        finally:
            tabs.model_inspection_JOB['rodando'] = False
            MT_JOB[f]['rodando'] = False
    MT_JOB[f].update(rodando=True, erro='', pct=0, fim='', passo=passo)
    threading.Thread(target=vai, daemon=True).start()
    return {'ok': True}


# ===== layer_twins =====
"""Twin layers: which expert of one layer corresponds to which of the other, only from the weights in the file. Nothing goes through the model.
Compares the router key (one row of ffn_gate_inp per expert), without the part common to all experts of the layer. Pair = each is the other's best match.
Chance cutoff: 60 random draws of two layers, the second with the column signs flipped; only 1 in every 1000 reaches it.
Same math as _rascunho/layer_twins/pairs.py, with the shapes taken from the file's table."""
layer_twins_SRV = None
LT = 'layer_twins'
LT_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), LT)
LT_SORTEIOS, LT_CORTE = 60, .999
LT_FALTA, LT_TRAVA = {}, threading.Lock()              # {model: ((path, size), why it cannot be done)}
MT_JOB[LT] = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}


def _lt_formas(ts):
    """({layer: tensor}, experts, width) or the refusal in one sentence."""
    r = {int(m[1]): ts[n] for n in ts for m in [re.fullmatch(r'blk\.(\d+)\.ffn_gate_inp\.weight', n)] if m}
    if not r:
        pv.fim('Este modelo não tem especialistas: não há o que parear.')
    formas = {tuple(t['dims']) for t in r.values()}
    if len(r) < 2 or len(formas) != 1 or len(min(formas)) != 2 or min(formas)[1] < 2 or any(t['tipo'] not in pv.LEITURA for t in r.values()):
        pv.fim('A escolha de especialistas deste modelo está num formato que esta aba não conhece.')
    d, ne = min(formas)
    return dict(sorted(r.items())), ne, d


def _lt_centra(x):
    x = x - x.mean(0)                                  # removes the part common to all experts
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0, n, 1)


def _lt_mutuos(a, b):
    """(indices in a, indices in b, cosine) of the pairs where each is the other's best match, and the best cosine of each row of a."""
    c = a @ b.T
    i, j = np.arange(len(a)), c.argmax(1)
    k = c.argmax(0)[j] == i
    return i[k], j[k], c[i[k], j[k]], c.max(1)


def _lt_mede(arq):
    """Runs in another process."""
    pecas, ne, d = _lt_formas(tabs._insp_pesos(arq))
    L, X = list(pecas), []
    n = len(L)
    total = n + n * (n - 1) // 2 + LT_SORTEIOS
    for t in pecas.values():
        X.append(pv.ler_disco(t, 0, t['n']).astype(np.float32).reshape(ne, d))
        print('passo', len(X), total, flush=True)
    if not all(np.isfinite(x).all() for x in X):
        pv.fim('A escolha de especialistas deste modelo tem números inválidos.')
    R, P, g = [_lt_centra(x) for x in X], {}, np.random.default_rng(2)
    for i in range(n):
        for j in range(i + 1, n):
            P[i, j] = _lt_mutuos(R[i], R[j])[:3]
        print('passo', n + len(P), total, flush=True)
    S = [_lt_mutuos(R[i], _lt_centra(X[j] * g.choice([-1, 1], d)))[2:] for i, j in g.integers(0, n, (LT_SORTEIOS, 2))]
    corte = float(np.quantile(np.concatenate([s[1] for s in S]), LT_CORTE))
    tabela, pares = [], {}
    for (i, j), (a, b, c) in P.items():
        k = np.flatnonzero(c > corte)
        k = k[np.argsort(-c[k], kind='stable')]
        # layer, layer, how many pairs pass the cutoff, their median cosine, how many at the same index
        tabela.append([L[i], L[j], len(k), round(float(np.median(c[k])), 4) if len(k) else None, int((a[k] == b[k]).sum())])
        pares[f'{L[i]}-{L[j]}'] = [[int(a[x]), int(b[x]), round(float(c[x]), 3)] for x in k]
    print(json.dumps({'camadas': L, 'especialistas': ne, 'largura': d, 'corte': corte, 'acaso': float(np.mean([(s[0] > corte).sum() / ne for s in S])), 'tabela': tabela, 'pares': pares}))


def _lt_modelos():
    """[[name, why it cannot be done or '']]: the tensor table of each file is read only once."""
    ms = tabs._insp_modelos()
    with LT_TRAVA:
        for n, m in ms.items():
            if LT_FALTA.get(n, (None,))[0] != (m['id'], m['tam']):
                try:
                    _lt_formas(tabs._insp_pesos(m['id']))
                    f = ''
                except (Exception, SystemExit) as e:
                    f = getattr(e, 'msg', None) or 'Não consegui ler o arquivo deste modelo.'
                LT_FALTA[n] = ((m['id'], m['tam']), f)
        return sorted(([n, LT_FALTA[n][1]] for n in ms), key=lambda x: (bool(x[1]), x[0].lower()))


def _lt_arq(nome):
    return os.path.join(LT_PASTA, nome + '.json')


def _lt_guardado(nome):
    """The saved result, if the model file is still the same; otherwise None."""
    try:
        r = json.load(open(_lt_arq(nome), encoding='utf-8'))
        return r if r['tam'] == tabs._insp_modelos()[nome]['tam'] else None
    except (OSError, ValueError, KeyError):
        return None


def layer_twins_r_estado(_, q):
    ms, todos, s = _lt_modelos(), tabs._insp_modelos(), layer_twins_SRV.SES.get('s')
    aqui = os.path.realpath(s.modelo) if s else ''
    carregado = next((n for n in todos if os.path.realpath(todos[n]['id']) == aqui), '')
    serve = [n for n, f in ms if not f]
    nome = next((n for n in (str(q.get('modelo') or ''), carregado, *serve) if n in serve), '')
    r = {'job': dict(MT_JOB[LT]), 'modelos': ms, 'carregado': carregado, 'modelo': nome, 'marca': '', 'res': None}
    try:
        r['marca'] = f'{nome}|{os.stat(_lt_arq(nome)).st_mtime_ns}|{todos[nome]["tam"]}'
    except (OSError, KeyError):
        return r
    if q.get('tem') != r['marca']:
        x = _lt_guardado(nome)
        if x:
            x.pop('pares')                             # the list of each pair comes separately, when it is clicked
            r['res'] = x
        else:
            r['marca'] = ''
    return r


def layer_twins_r_par(_, q):
    r = _lt_guardado(str(q.get('modelo') or '')) if str(q.get('modelo') or '') in tabs._insp_modelos() else None
    x = (r or {}).get('pares', {}).get(f"{q.get('a')}-{q.get('b')}")
    if x is None:
        pv.fim('Esse par não está medido neste modelo.')
    return {'pares': x}


def layer_twins_r_medir(_, q):
    nome, ms = str(q.get('modelo') or ''), tabs._insp_modelos()
    if nome not in ms:
        pv.fim('Este modelo não está na lista.')
    falta = dict(_lt_modelos()).get(nome)
    if falta:
        pv.fim(falta)
    if tabs.model_inspection_JOB['rodando']:
        pv.fim('Outra aba está lendo um arquivo de modelo. Espere ela terminar.')
    m = ms[nome]

    def roda():
        r = json.loads(_mt_processo(LT, '_lt_mede', m['id']))
        tabs._insp_grava(_lt_arq(nome), json.dumps(dict(r, modelo=nome, tam=m['tam'], quando=time.strftime('%d/%m %H:%M'))))
    return _mt_leitura(LT, nome, roda, 'comparando as camadas de ' + nome)


def layer_twins_r_parar(_, q):
    if not MT_JOB[LT]['rodando']:
        pv.fim('Nada em andamento.')
    tabs.model_inspection_JOB['parou'] = True
    if tabs.model_inspection_JOB['proc']:
        tabs.model_inspection_JOB['proc'].terminate()
    return {'ok': True}


def layer_twins_rotas():
    return {'layer_twins_estado': layer_twins_r_estado, 'layer_twins_par': layer_twins_r_par, 'layer_twins_medir': layer_twins_r_medir, 'layer_twins_parar': layer_twins_r_parar}


def layer_twins_ligar(srv):
    global layer_twins_SRV
    layer_twins_SRV = srv
    srv.SEM_TRAVA.update(layer_twins_rotas())
    srv.SO_DONO.update({'layer_twins_medir', 'layer_twins_parar'})


# ===== circuit_maker =====
MT_JOB['circuit_maker'] = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
