"""tools/add_policy_event.py 的自测：python tests/test_add_policy_event.py"""
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import add_policy_event as A  # noqa: E402

T = dt.date(2026, 12, 10)
BASE = {"date": "2026-12-10", "category": "货币", "event": "央行宣布降准 0.5 个百分点", "score": "1",
        "cooling": "0", "source": "https://www.pbc.gov.cn/x/1.html"}
OLD = [{"date": "2026-12-07", "category": "重要会议", "event": "中央政治局会议", "score": "1", "cooling": "0",
        "source": "https://www.news.cn/a.htm"}]


def errs(**kw):
    return A.check({**BASE, **kw}, OLD, T)


assert errs() == [], errs()
assert errs(date="2026-12-11"), "未来日期要拒绝"
assert errs(date="2026-11-20"), "超过 14 天要拒绝"
assert A.check({**BASE, "date": "2026-11-20"}, OLD, T, allow_old=True) == []
assert errs(date="2026/12/10"), "日期格式"
assert errs(category="股市"), "类别不在清单"
assert errs(score="3") and errs(score="x"), "分数范围"
assert errs(score="-2") == []
assert errs(cooling="1", score="1"), "降温类不能是正分"
assert errs(cooling="1", score="-1") == []
assert errs(source="http://a.com/x"), "要 https"
assert errs(event="短"), "事件太短"
assert errs(event="a\nb c d"), "换行"
assert errs(source="https://www.news.cn/a.htm"), "来源重复"
assert errs(date="2026-12-07", category="重要会议", source="https://b.com/y"), "同日同类别重复"

# 现有文件读进来再写出，内容不变
rows = A.read_rows()
assert rows, "政策事件表为空？"
assert A.render(rows) == A.CSV.read_text(encoding="utf-8"), "读写一遍后文件内容变了"
print("add_policy_event 自测通过")
