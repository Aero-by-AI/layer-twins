"""Tests without a model: small files made on the spot. Run: python tests.py"""
import contextlib
import io
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import tabs
import model_tabs



class CamadasIrmas(unittest.TestCase):
    """The Twin layers tab with planted layers: finds the shuffled pairs, does not invent a pair where there is none, refuses in one sentence and stores."""

    def setUp(self):
        self.pasta, self.processo = tempfile.mkdtemp(), model_tabs._mt_processo
        self.addCleanup(shutil.rmtree, self.pasta, True)
        self.srv, self.ms = SimpleNamespace(SES={}, SEM_TRAVA=set(), SO_DONO=set()), {}
        for alvo, k, v in ((model_tabs, 'LT_PASTA', self.pasta + '/lt'), (model_tabs, 'layer_twins_SRV', self.srv), (tabs, '_insp_modelos', lambda: self.ms), (model_tabs, '_mt_processo', lambda f, fn, *a: self.sai(*a))):
            p = patch.object(alvo, k, v)
            p.start()
            self.addCleanup(p.stop)
        model_tabs.LT_FALTA.clear()
        model_tabs.MT_JOB['layer_twins'].update(rodando=False, erro='')
        tabs.model_inspection_JOB.update(rodando=False, parou=False, proc=None)

    def arquivo(self, nome, pecas):
        """pecas: {name: matrix}; F32 only."""
        s, cab, corpo = (lambda x: struct.pack('<Q', len(x)) + x.encode()), b'', b''
        for n, x in pecas.items():
            x = np.asarray(x, '<f4')
            cab += s(n) + struct.pack(f'<I{x.ndim}Q', x.ndim, *x.shape[::-1]) + struct.pack('<IQ', 0, len(corpo))
            corpo += x.tobytes() + bytes(-x.nbytes % 32)
        cab = b'GGUF' + struct.pack('<IQQ', 3, len(pecas), 0) + cab
        a = os.path.join(self.pasta, nome + '.gguf')
        open(a, 'wb').write(cab + bytes(-len(cab) % 32) + corpo)
        self.ms[nome] = {'id': a, 'nome': nome, 'gb': 0, 'tam': os.path.getsize(a)}
        return a

    def irmas(self, ne=24, d=160):
        """Layers 1 and 3: the same one, shuffled and with noise. Layer 4: unrelated. All added to a large common part, which must not count."""
        g = np.random.default_rng(6)
        x, self.ordem = g.normal(size=(ne, d)), g.permutation(ne)
        comum = 20 * g.normal(size=d)
        return {f'blk.{c}.ffn_gate_inp.weight': m + comum for c, m in ((1, x), (3, x[self.ordem] + .4 * g.normal(size=(ne, d))), (4, g.normal(size=(ne, d))))}

    def sai(self, arq):
        with contextlib.redirect_stdout(io.StringIO()) as f:
            model_tabs._lt_mede(arq)
        return f.getvalue().strip().split('\n')[-1]

    def espera(self):
        t = time.time()
        while model_tabs.MT_JOB['layer_twins']['rodando'] and time.time() - t < 5:
            time.sleep(.01)

    def recusa(self, fn, texto):
        with self.assertRaises(SystemExit) as e:
            fn()
        self.assertIn(texto, e.exception.msg)

    def test_acha_as_irmas_plantadas(self):
        r = json.loads(self.sai(self.arquivo('m', self.irmas())))
        self.assertEqual((r['camadas'], r['especialistas'], r['largura']), ([1, 3, 4], 24, 160))
        T = {(a, b): x for a, b, *x in r['tabela']}
        self.assertEqual(T[1, 3][0], 24)                         # all paired, and each with its own
        self.assertEqual({(int(self.ordem[j]), j) for j in range(24)}, {(a, b) for a, b, _ in r['pares']['1-3']})
        self.assertEqual(T[1, 3][2], int((self.ordem == np.arange(24)).sum()))
        self.assertAlmostEqual(T[1, 3][1], 1 / math.sqrt(1 + .4 ** 2), 1)
        self.assertLessEqual(max(T[1, 4][0], T[3, 4][0]), 2)     # unrelated: only chance
        self.assertLess(r['corte'], .5)
        c = [x[2] for x in r['pares']['1-3']]
        self.assertEqual(c, sorted(c, reverse=True))

    def test_mesma_conta_da_origem(self):
        a, b = (model_tabs._lt_centra(np.random.default_rng(k).normal(size=(30, 12))) for k in (1, 2))
        i, j, c, _ = model_tabs._lt_mutuos(a, b)
        M = a @ b.T
        self.assertEqual(list(zip(i, j)), [(x, y) for x in range(30) for y in range(30) if M[x, y] == M[x].max() == M[:, y].max()])
        np.testing.assert_allclose(c, M[i, j])
        self.assertTrue(np.isfinite(model_tabs._lt_centra(np.ones((3, 4)))).all())     # equal rows: zero is left, not an error

    def test_recusa_em_uma_frase(self):
        p, n = self.irmas(), 'blk.3.ffn_gate_inp.weight'
        for q, texto in (({'blk.0.attn_q.weight': np.ones((2, 2))}, 'não tem especialistas'), ({**p, n: np.ones((8, 160))}, 'num formato'), ({n: p[n]}, 'num formato'), ({**p, n: p[n] * np.nan}, 'números inválidos')):
            self.recusa(lambda: self.sai(self.arquivo('m', q)), texto)

    def test_mede_guarda_e_da_o_par(self):
        self.arquivo('b', self.irmas())
        self.arquivo('a-sem', {'blk.0.attn_q.weight': np.ones((2, 2))})
        r = model_tabs.layer_twins_r_estado(None, {})
        self.assertEqual((r['modelos'], r['modelo'], r['marca'], r['res']), ([['b', ''], ['a-sem', 'Este modelo não tem especialistas: não há o que parear.']], 'b', '', None))
        self.recusa(lambda: model_tabs.layer_twins_r_medir(None, {'modelo': 'a-sem'}), 'não tem especialistas')
        self.recusa(lambda: model_tabs.layer_twins_r_medir(None, {'modelo': '../x'}), 'não está na lista')
        self.recusa(lambda: model_tabs.layer_twins_r_par(None, {'modelo': 'b', 'a': '1', 'b': '3'}), 'não está medido')
        model_tabs.layer_twins_r_medir(None, {'modelo': 'b'})
        self.espera()
        r = model_tabs.layer_twins_r_estado(None, {})
        self.assertEqual((r['job']['erro'], r['res']['modelo'], 'pares' in r['res']), ('', 'b', False))
        self.assertIsNone(model_tabs.layer_twins_r_estado(None, {'tem': r['marca']})['res'])
        self.assertEqual(len(model_tabs.layer_twins_r_par(None, {'modelo': 'b', 'a': '1', 'b': '3'})['pares']), 24)
        self.recusa(lambda: model_tabs.layer_twins_r_par(None, {'modelo': '../x', 'a': '1', 'b': '3'}), 'não está medido')
        self.ms['b']['tam'] += 1                                 # the model file changed: the measurement is no longer valid
        self.assertEqual(model_tabs.layer_twins_r_estado(None, {})['marca'], '')

    def test_uma_leitura_por_vez_e_so_o_dono(self):
        self.arquivo('b', self.irmas())
        self.recusa(lambda: model_tabs.layer_twins_r_parar(None, {}), 'Nada em andamento')
        tabs.model_inspection_JOB['rodando'] = True
        self.recusa(lambda: model_tabs.layer_twins_r_medir(None, {'modelo': 'b'}), 'Outra aba está lendo')
        tabs.model_inspection_JOB['rodando'] = False
        model_tabs.layer_twins_ligar(self.srv)
        self.assertEqual(self.srv.SO_DONO, {'layer_twins_medir', 'layer_twins_parar'})
        self.assertEqual(self.srv.SEM_TRAVA, set(model_tabs.layer_twins_rotas()))

    @unittest.skipUnless(sys.platform == 'linux', 'so no Linux')
    def test_no_processo_a_parte(self):
        self.assertEqual(json.loads(self.processo('layer_twins', '_lt_mede', self.arquivo('b', self.irmas())))['especialistas'], 24)


if __name__ == '__main__':
    unittest.main(warnings='ignore')
