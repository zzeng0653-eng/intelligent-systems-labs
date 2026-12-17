
import json, pathlib
d = sorted(pathlib.Path(r"D:\9个课设\lr2\runs").iterdir(), key=lambda p: p.stat().st_mtime)[-1]
m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
print("каталог:", d.name)
print("retrieval:", json.dumps(m["retrieval"], ensure_ascii=False))
print("passed_share:", json.dumps(m["passed_share"], ensure_ascii=False))
for name, data in m["modes"].items():
    print(f"\n{name}: acc={data['accuracy']:.3f}  запросов={data['requests']}")
    print("  по классам:", json.dumps(data["per_class_recall"], ensure_ascii=False))
    print("  верных ссылок:", data["correct_links"], "из", data["link_candidates"], "=",
          round(data["correct_link_share"], 3) if data["correct_link_share"] else None)
    st = dict(sorted(data["parse_status"].items(), key=lambda kv: -kv[1]))
    top = list(st.items())[:4]
    total_bad = sum(v for k, v in st.items() if k != "ok")
    print("  разбор: ok =", st.get("ok", 0), "| Problemных:", total_bad, "| примеры:", top)
if "transition_llm_only_to_rag3" in m:
    print("\nпереход llm_only -> rag3:", m["transition_llm_only_to_rag3"])
