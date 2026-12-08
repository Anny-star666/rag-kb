# -*- coding: utf-8 -*-
import csv

with open('eval_result.csv', encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        if r['id'] in ('8', '14'):
            print(f"题{r['id']}：标准页={r['gold_pages']}  实际召回={r['hit_pages']}")
            print(f"  问题：{r['question'][:50]}")
            print(f"  答案：{r['answer'][:200]}")
            print()