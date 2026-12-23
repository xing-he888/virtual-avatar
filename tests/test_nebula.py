"""临时双库验证记忆海快照，不触碰用户数据。"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dh.memory.store import MemoryStore
from dh.memory_v2 import DynamicMemoryV2
from dh.memory_v2.nebula import build


def test_nebula():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'sample.db'
        db = MemoryStore(str(path))
        db.declare_pred('住址', 0)
        oid = db.add_obs(20, 'told', 'text', '你好，我住南山', source='用户', rel=1, seg_bnd=0)
        fid, _ = db.write_fact('用户', '住址', '南山', 20, oid, rel=1, conf=.92)
        db.commit()
        first = build(path)
        assert {n['kind'] for n in first['nodes']} == {'episode', 'concept', 'fact'}
        assert not path.with_name('sample_v2.db').exists()
        v = DynamicMemoryV2(str(path.with_name('sample_v2.db')), prefer_bge=False)
        text = '画画让我很放松'
        db.add_obs(30, 'told', 'text', text, source='用户', rel=1, seg_bnd=0)
        db.commit()
        ep = v.ingest_turn(text, t=30)['ep_id']
        v.ingest_turn('画画时我觉得很放松', t=90000)
        v.sleep_consolidate(t=90005)
        v.ingest_turn('喝茶和画画没有关系', t=90010)
        data = build(path, now=90100)
        assert {n['kind'] for n in data['nodes']} == {'schema', 'concept', 'episode', 'fact'}
        byid = {n['id']: n for n in data['nodes']}
        assert all(e['source'] in byid and e['target'] in byid for e in data['edges'])
        assert {e['polarity'] for e in data['edges']} == {1, -1}
        assert {e['rel'] for e in data['edges']} >= {'about','topic','support','source','diff'}
        assert byid[f'ep:{ep}']['quotes'] == [text]
        assert 0 < byid[f'ep:{ep}']['recall'] < 1
        assert sum(n.get('text') == text for n in data['nodes']) == 1
        v.mark_sensitive(ep)
        db.retract_fact(fid, 90200)
        db.commit()
        result = json.dumps(build(path), ensure_ascii=False)
        assert text not in result and '南山' not in result
        v.retract_by_text('喝茶和画画', 90300)
        assert '喝茶和画画' not in json.dumps(build(path), ensure_ascii=False)
        v.close()
        db.close()


if __name__ == '__main__':
    test_nebula()
    print('PASS: nebula')
