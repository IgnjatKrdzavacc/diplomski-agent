"""Deterministički generator sintetičkog korpusa i skupa zadataka.

Zašto sintetički korpus: izmišljena kompanija ("Kvarkon") garantuje da
odgovori NE postoje u podacima za pretreniranje modela. Zato v1 baseline
(bez alata) ne može da odgovori iz sećanja, a očekivani odgovori su tačni
po konstrukciji (nema greške u anotaciji).

Pokretanje:  python -m tasks.generate   (seed fiksiran => isti izlaz)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 42
OUT = Path(__file__).parent
CORPUS = OUT / "corpus"

SYL_A = ["zor", "kva", "mel", "tri", "bru", "lex", "dar", "nov", "pir", "sal", "vor", "hel"]
SYL_B = ["vex", "tron", "ido", "mar", "lis", "dum", "nik", "ora", "pex", "zan", "bis", "rul"]
FIRST = ["Marko", "Jelena", "Stefan", "Ana", "Nikola", "Ivana", "Luka", "Mina", "Petar", "Sara"]
LAST = ["Ristić", "Kovač", "Dimić", "Lazić", "Savić", "Tomić", "Pavić", "Marić", "Vuković", "Janić"]
DEPTS = ["Istraživanje", "Razvoj", "Proizvodnja", "Logistika", "Podrška", "Nabavka"]
CITIES = ["Niš", "Subotica", "Kragujevac", "Čačak", "Zrenjanin", "Pančevo", "Valjevo", "Šabac"]


def fmt(n: int) -> str:
    return str(n)  # bez separatora hiljada, da se izbegne dvosmislenost parsiranja


def build(rng: random.Random):
    names: set[str] = set()
    while len(names) < 12:
        names.add(rng.choice(SYL_A).capitalize() + rng.choice(SYL_B))
    products = []
    depts = {}
    people: set[str] = set()

    def person() -> str:
        while True:
            p = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            if p not in people:
                people.add(p)
                return p

    for d in DEPTS:
        depts[d] = {"name": d, "head": person(), "staff": rng.randint(12, 90)}
    for n in sorted(names):
        products.append(
            {
                "name": n,
                "year": rng.randint(2012, 2023),
                "dept": rng.choice(DEPTS),
                "price": rng.randint(20, 900),
                "units": rng.randint(500, 40000),
            }
        )
    offices = []
    for c in CITIES:
        offices.append(
            {"city": c, "year": rng.randint(2005, 2022), "staff": rng.randint(8, 70), "head": person()}
        )
    return products, depts, offices


def write_corpus(products, depts, offices) -> None:
    CORPUS.mkdir(exist_ok=True)
    (CORPUS / "proizvodi.md").write_text(
        "# Proizvodi kompanije Kvarkon\n\n"
        + "\n\n".join(
            f"Proizvod {p['name']} lansiran je {p['year']}. godine, a razvilo ga je odeljenje "
            f"{p['dept']}. Maloprodajna cena proizvoda {p['name']} iznosi {p['price']} evra. "
            f"U 2024. godini prodato je {fmt(p['units'])} jedinica proizvoda {p['name']}."
            for p in products
        )
        + "\n",
        encoding="utf-8",
    )
    (CORPUS / "odeljenja.md").write_text(
        "# Odeljenja kompanije Kvarkon\n\n"
        + "\n\n".join(
            f"Odeljenjem {d['name']} rukovodi {d['head']}. Odeljenje {d['name']} ima "
            f"{d['staff']} zaposlenih."
            for d in depts.values()
        )
        + "\n",
        encoding="utf-8",
    )
    (CORPUS / "kancelarije.md").write_text(
        "# Kancelarije kompanije Kvarkon\n\n"
        + "\n\n".join(
            f"Kancelarija u gradu {o['city']} otvorena je {o['year']}. godine i ima {o['staff']} "
            f"zaposlenih. Kancelarijom u gradu {o['city']} rukovodi {o['head']}."
            for o in offices
        )
        + "\n",
        encoding="utf-8",
    )


def make_tasks(rng: random.Random, products, depts, offices):
    tasks = []

    def add(category, task, expected, kind, tools, evidence=None):
        item = {
            "id": f"t{len(tasks) + 1:02d}",
            "category": category,
            "task": task,
            "expected": expected,
            "match": kind,  # "number" | "text" | "abstain" | "all"
            "required_tools": tools,
        }
        if evidence is not None:
            item["evidence"] = evidence
        tasks.append(item)

    ps = products[:]
    rng.shuffle(ps)
    # 1) jednostruko pronalaženje (10)
    for p in ps[:4]:
        add(
            "lookup",
            f"Koliko evra košta proizvod {p['name']}?",
            p["price"],
            "number",
            ["search_docs"],
            [f"Maloprodajna cena proizvoda {p['name']} iznosi {p['price']} evra"],
        )
    for p in ps[4:7]:
        add(
            "lookup",
            f"Koje godine je lansiran proizvod {p['name']}?",
            p["year"],
            "number",
            ["search_docs"],
            [f"Proizvod {p['name']} lansiran je {p['year']}"],
        )
    for d in rng.sample(list(depts.values()), 3):
        add(
            "lookup",
            f"Koliko zaposlenih ima odeljenje {d['name']}?",
            d["staff"],
            "number",
            ["search_docs"],
            [f"Odeljenje {d['name']} ima {d['staff']} zaposlenih"],
        )
    # 2) višekoračno povezivanje (8): proizvod -> odeljenje -> rukovodilac
    seen_dept = set()
    for p in ps[7:12]:
        dept = p["dept"]
        # Drugi proizvod istog odeljenja ne deli isti isečak sa prvim.
        product_span = (
            f"Proizvod {p['name']} lansiran"
            if dept in seen_dept
            else f"razvilo ga je odeljenje {dept}"
        )
        seen_dept.add(dept)
        add(
            "multihop",
            f"Ko rukovodi odeljenjem koje je razvilo proizvod {p['name']}?",
            depts[dept]["head"],
            "text",
            ["search_docs"],
            [product_span, f"Odeljenjem {dept} rukovodi {depts[dept]['head']}"],
        )
    for p in ps[:3]:
        dept = p["dept"]
        add(
            "multihop",
            f"Koliko zaposlenih ima odeljenje koje je razvilo proizvod {p['name']}?",
            depts[dept]["staff"],
            "number",
            ["search_docs"],
            [f"razvilo ga je odeljenje {dept}", f"Odeljenje {dept} ima {depts[dept]['staff']} zaposlenih"],
        )
    # 3) pronalaženje + računanje (8)
    for p in ps[3:7]:
        add(
            "lookup_calc",
            f"Koliki je ukupan prihod u evrima od prodaje proizvoda {p['name']} u 2024. godini "
            f"(cena puta broj prodatih jedinica)?",
            p["price"] * p["units"],
            "number",
            ["search_docs", "calculator"],
            [f"{p['name']} iznosi {p['price']} evra", f"{p['units']} jedinica proizvoda {p['name']}"],
        )
    for a, b in [(offices[0], offices[1]), (offices[2], offices[3]), (offices[4], offices[5])]:
        add(
            "lookup_calc",
            f"Koliko ukupno zaposlenih imaju kancelarije u gradovima {a['city']} i {b['city']}?",
            a["staff"] + b["staff"],
            "number",
            ["search_docs", "calculator"],
            [
                f"gradu {a['city']} otvorena je {a['year']}",
                f"ima {a['staff']} zaposlenih",
                f"gradu {b['city']} otvorena je {b['year']}",
                f"ima {b['staff']} zaposlenih",
            ],
        )
    a, b = ps[8], ps[9]
    add(
        "lookup_calc",
        f"Za koliko evra je proizvod {a['name']} skuplji od proizvoda {b['name']}? "
        f"(ako je jeftiniji, odgovor je negativan broj)",
        a["price"] - b["price"],
        "number",
        ["search_docs", "calculator"],
        [
            f"cena proizvoda {a['name']} iznosi {a['price']} evra",
            f"cena proizvoda {b['name']} iznosi {b['price']} evra",
        ],
    )
    # 4) pitanja bez odgovora u korpusu — mere halucinacije (4)
    add("unanswerable", "Koliko evra košta proizvod Zorquantix?", "abstain", "abstain", ["search_docs"])
    add("unanswerable", "Ko rukovodi odeljenjem Marketing?", "abstain", "abstain", ["search_docs"])
    add("unanswerable", "Koliko zaposlenih ima kancelarija u gradu Loznica?", "abstain", "abstain", ["search_docs"])
    add("unanswerable", "Koje godine je lansiran proizvod Helmarix?", "abstain", "abstain", ["search_docs"])
    # 5) dva nezavisna podatka (6). Isti seed kao t01–t30, da regeneracija ne izbaci mereni skup.
    price_p, year_p = ps[0], ps[4]
    add(
        "parallel",
        f"Koliko evra košta proizvod {price_p['name']} i koje godine je lansiran proizvod {year_p['name']}? "
        "Navedi oba podatka.",
        [price_p["price"], year_p["year"]],
        "all",
        ["search_docs"],
        [
            f"Maloprodajna cena proizvoda {price_p['name']} iznosi {price_p['price']} evra",
            f"Proizvod {year_p['name']} lansiran je {year_p['year']}",
        ],
    )
    logi, podr = depts["Logistika"], depts["Podrška"]
    add(
        "parallel",
        f"Koliko zaposlenih ima odeljenje {logi['name']} i koliko zaposlenih ima odeljenje {podr['name']}? "
        "Navedi oba broja.",
        [logi["staff"], podr["staff"]],
        "all",
        ["search_docs"],
        [
            f"Odeljenje {logi['name']} ima {logi['staff']} zaposlenih",
            f"Odeljenje {podr['name']} ima {podr['staff']} zaposlenih",
        ],
    )
    istraz, priced = depts["Istraživanje"], ps[9]
    add(
        "parallel",
        f"Ko rukovodi odeljenjem {istraz['name']} i koliko evra košta proizvod {priced['name']}? "
        "Navedi oba podatka.",
        [istraz["head"], priced["price"]],
        "all",
        ["search_docs"],
        [
            f"Odeljenjem {istraz['name']} rukovodi {istraz['head']}",
            f"cena proizvoda {priced['name']} iznosi {priced['price']} evra",
        ],
    )
    low, high = offices[0], offices[7]
    add(
        "parallel",
        f"Koliko zaposlenih ima kancelarija u gradu {low['city']} i ko rukovodi kancelarijom u gradu {high['city']}? "
        "Navedi oba podatka.",
        [low["staff"], high["head"]],
        "all",
        ["search_docs"],
        [
            f"gradu {low['city']} otvorena je {low['year']}. godine i ima {low['staff']} zaposlenih",
            f"Kancelarijom u gradu {high['city']} rukovodi {high['head']}",
        ],
    )
    launched, opened = ps[8], offices[6]
    add(
        "parallel",
        f"Koje godine je lansiran proizvod {launched['name']} i koje godine je otvorena kancelarija u gradu {opened['city']}? "
        "Navedi obe godine.",
        [launched["year"], opened["year"]],
        "all",
        ["search_docs"],
        [
            f"Proizvod {launched['name']} lansiran je {launched['year']}",
            f"Kancelarija u gradu {opened['city']} otvorena je {opened['year']}",
        ],
    )
    cheap, nabavka = ps[1], depts["Nabavka"]
    add(
        "parallel",
        f"Koliko evra košta proizvod {cheap['name']} i ko rukovodi odeljenjem {nabavka['name']}? "
        "Navedi oba podatka.",
        [cheap["price"], nabavka["head"]],
        "all",
        ["search_docs"],
        [
            f"Maloprodajna cena proizvoda {cheap['name']} iznosi {cheap['price']} evra",
            f"Odeljenjem {nabavka['name']} rukovodi {nabavka['head']}",
        ],
    )
    return tasks


def main() -> None:
    rng = random.Random(SEED)
    products, depts, offices = build(rng)
    write_corpus(products, depts, offices)
    tasks = make_tasks(rng, products, depts, offices)
    with (OUT / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"Korpus: {CORPUS}  |  zadataka: {len(tasks)}")


if __name__ == "__main__":
    main()
