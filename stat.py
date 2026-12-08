import csv, glob

print(f"{'文件':<32} {'题数':<6} {'通过':<6} {'准确率':<8} {'拒答/纠正'}")
print("=" * 78)

for f in sorted(glob.glob("eval_result*.csv")):
    with open(f, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))

    ok = sum(1 for r in rows if r["refuse_correct"].strip().lower() == "true")
    refused = sum(1 for r in rows if r["refused"].strip().lower() == "true")
    corrected = sum(1 for r in rows
                    if r["type"].startswith("陷阱")
                    and not r["expect_refuse"].strip().lower() == "true"
                    and r["refuse_correct"].strip().lower() == "true")

    print(f"{f:<32} {len(rows):<6} {ok:<6} {ok/len(rows)*100:>5.1f}%   {refused}拒/{corrected}纠")
