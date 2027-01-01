"""Real Uberon OBO ontology parser & ultrasound anatomy taxonomy for SAMe CSG.

Parses OBO Foundry `basic.obo` (CC BY 3.0) to ground SAMe's 11 core organs and their
anatomical subregions (`part_of` / `is_a` descendants + exact/related synonyms + IDs).
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any

# Exact official Uberon IDs for SAMe's 11 core organs (verified against OBO Foundry)
CORE_ORGAN_UBERON_SEEDS: dict[str, tuple[str, list[str]]] = {
    "aorta": ("UBERON:0000947", ["aorta", "abdominal aorta", "thoracic aorta", "aortic arch"]),
    "bladder": ("UBERON:0001255", ["urinary bladder", "bladder"]),
    "heart": ("UBERON:0000948", ["heart", "cardiac", "myocardium", "pericardium"]),
    "left_kidney": ("UBERON:0004538", ["left kidney", "left renal"]),
    "right_kidney": ("UBERON:0004539", ["right kidney", "right renal"]),
    "liver": ("UBERON:0002107", ["liver", "hepatic", "hepatobiliary"]),
    "lung": ("UBERON:0002048", ["lung", "pulmonary", "pleura", "pleural"]),
    "pancreas": ("UBERON:0001264", ["pancreas", "pancreatic"]),
    "spleen": ("UBERON:0002106", ["spleen", "splenic"]),
    "thyroid": ("UBERON:0002046", ["thyroid", "thyroid gland"]),
    "ivc": ("UBERON:0001072", ["inferior vena cava", "ivc"]),
}

# Curated clinically important ultrasound subregion aliases & canonical organ mapping.
# Terms are cross-linked to Uberon IDs automatically when present in `basic.obo`.
ULTRASOUND_SUBREGION_ALIASES: dict[str, dict[str, list[str]]] = {
    "liver": {
        "porta hepatis": ["porta hepatis", "hepatic hilum", "liver hilum"],
        "gallbladder fossa": ["gallbladder fossa", "gallbladder", "gall bladder", "cholecyst", "biliary fossa"],
        "hepatic dome": ["hepatic dome", "dome of liver", "liver dome", "subdiaphragmatic"],
        "right hepatic lobe": ["right lobe of liver", "right hepatic lobe", "right lobe"],
        "left hepatic lobe": ["left lobe of liver", "left hepatic lobe", "left lobe"],
        "caudate lobe": ["caudate lobe"],
        "hepatic vein": ["hepatic vein", "hepatic venous"],
        "portal vein": ["portal vein", "portal venous", "main portal vein"],
        "common bile duct": ["common bile duct", "bile duct", "biliary tree", "intrahepatic bile duct", "biliary tract"],
        "morrison pouch": ["morison's pouch", "morrison's pouch", "hepatorenal recess", "hepatorenal pouch"],
    },
    "left_kidney": {
        "left renal hilum": ["left renal hilum", "left kidney hilum"],
        "left upper pole": ["left upper pole", "upper pole of left kidney", "superior pole of left kidney"],
        "left lower pole": ["left lower pole", "lower pole of left kidney", "inferior pole of left kidney"],
        "left renal cortex": ["left renal cortex", "left kidney cortex"],
        "left renal pelvis": ["left renal pelvis", "left hydronephrosis", "left collecting system"],
        "left ureter": ["left ureter", "left ureterovesical", "left ureteropelvic"],
    },
    "right_kidney": {
        "right renal hilum": ["right renal hilum", "right kidney hilum"],
        "right upper pole": ["right upper pole", "upper pole of right kidney", "superior pole of right kidney"],
        "right lower pole": ["right lower pole", "lower pole of right kidney", "inferior pole of right kidney"],
        "right renal cortex": ["right renal cortex", "right kidney cortex"],
        "right renal pelvis": ["right renal pelvis", "right hydronephrosis", "right collecting system"],
        "right ureter": ["right ureter", "right ureterovesical", "right ureteropelvic"],
    },
    "pancreas": {
        "pancreatic head": ["head of pancreas", "pancreatic head", "uncinate process"],
        "pancreatic body": ["body of pancreas", "pancreatic body"],
        "pancreatic tail": ["tail of pancreas", "pancreatic tail"],
        "pancreatic duct": ["pancreatic duct", "duct of wirsung", "main pancreatic duct"],
        "pancreatic neck": ["neck of pancreas", "pancreatic neck"],
    },
    "spleen": {
        "splenic hilum": ["splenic hilum", "hilum of spleen"],
        "splenic vein": ["splenic vein", "splenic artery"],
        "splenic capsule": ["splenic capsule", "subcapsular spleen", "perisplenic"],
        "upper pole of spleen": ["superior pole of spleen", "upper pole of spleen"],
        "lower pole of spleen": ["inferior pole of spleen", "lower pole of spleen"],
    },
    "bladder": {
        "bladder dome": ["bladder dome", "dome of urinary bladder", "apex of bladder"],
        "bladder neck": ["bladder neck", "vesical neck"],
        "bladder trigone": ["trigone", "bladder trigone"],
        "bladder wall": ["bladder wall", "detrusor"],
        "ureteral orifice": ["ureteral orifice", "ureteric orifice", "uvj"],
    },
    "heart": {
        "left ventricle": ["left ventricle", "left ventricular", "lv "],
        "right ventricle": ["right ventricle", "right ventricular", "rv "],
        "left atrium": ["left atrium", "left atrial"],
        "right atrium": ["right atrium", "right atrial"],
        "mitral valve": ["mitral valve", "bicuspid valve"],
        "aortic valve": ["aortic valve"],
        "tricuspid valve": ["tricuspid valve"],
        "pericardial cavity": ["pericardial cavity", "pericardial effusion", "pericardium", "pericardial"],
        "interventricular septum": ["interventricular septum", "ventricular septum"],
    },
    "lung": {
        "pleural cavity": ["pleural cavity", "pleural effusion", "pleural space", "pneumothorax", "hemothorax"],
        "right upper lobe": ["right upper lobe"],
        "right middle lobe": ["right middle lobe"],
        "right lower lobe": ["right lower lobe"],
        "left upper lobe": ["left upper lobe"],
        "left lower lobe": ["left lower lobe"],
        "lung apex": ["lung apex", "apex of lung"],
        "lung base": ["lung base", "costophrenic", "diaphragmatic pleura"],
    },
    "thyroid": {
        "right thyroid lobe": ["right lobe of thyroid", "right thyroid lobe"],
        "left thyroid lobe": ["left lobe of thyroid", "left thyroid lobe"],
        "thyroid isthmus": ["thyroid isthmus", "isthmus of thyroid"],
        "thyroid nodule": ["thyroid nodule", "thyroid cyst"],
        "parathyroid": ["parathyroid"],
    },
    "aorta": {
        "ascending aorta": ["ascending aorta"],
        "aortic arch": ["aortic arch", "arch of aorta"],
        "descending thoracic aorta": ["descending aorta", "thoracic aorta"],
        "abdominal aorta": ["abdominal aorta", "infrarenal aorta", "suprarenal aorta"],
        "aortic root": ["aortic root"],
        "aortic bifurcation": ["aortic bifurcation", "common iliac"],
    },
    "ivc": {
        "intrahepatic ivc": ["intrahepatic ivc", "hepatic ivc", "retrohepatic ivc"],
        "suprahepatic ivc": ["suprahepatic ivc", "ivc-ra junction", "cavoatrial"],
        "infrarenal ivc": ["infrarenal ivc", "distal ivc"],
        "renal vein confluence": ["renal vein", "left renal vein", "right renal vein"],
    },
}

_SYN_RE = re.compile(r'^synonym:\s+"([^"]+)"\s+(EXACT|BROAD|NARROW|RELATED)')
_REL_RE = re.compile(r'^relationship:\s+part_of\s+(UBERON:\d+)')
_ISA_RE = re.compile(r'^is_a:\s+(UBERON:\d+)')


@dataclass
class OntologyTerm:
    uberon_id: str
    name: str
    definition: str = ""
    synonyms: list[str] = field(default_factory=list)
    parents_part_of: list[str] = field(default_factory=list)
    parents_is_a: list[str] = field(default_factory=list)
    is_obsolete: bool = False


@dataclass
class AnatomyOntology:
    """Ontology-grounded taxonomy for SAMe's 11 core organs."""

    organ_uberon_ids: dict[str, str]
    organ_aliases: dict[str, list[str]]
    # organ -> {canonical_location: {"uberon_id": str, "aliases": [str], "source": str}}
    locations_by_organ: dict[str, dict[str, dict[str, Any]]]
    # Reverse lookup: lowercased phrase -> (organ, canonical_location, uberon_id)
    location_phrase_index: dict[str, tuple[str, str, str]] = field(default_factory=dict)
    total_uberon_terms_parsed: int = 0
    total_matched_uberon_locations: int = 0

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "organ_uberon_ids": self.organ_uberon_ids,
            "organ_aliases": self.organ_aliases,
            "locations_by_organ": self.locations_by_organ,
            "total_uberon_terms_parsed": self.total_uberon_terms_parsed,
            "total_matched_uberon_locations": self.total_matched_uberon_locations,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "AnatomyOntology":
        d = json.loads(path.read_text(encoding="utf-8"))
        ont = cls(
            organ_uberon_ids=d["organ_uberon_ids"],
            organ_aliases=d["organ_aliases"],
            locations_by_organ=d["locations_by_organ"],
            total_uberon_terms_parsed=d.get("total_uberon_terms_parsed", 0),
            total_matched_uberon_locations=d.get("total_matched_uberon_locations", 0),
        )
        ont._rebuild_phrase_index()
        return ont

    def _rebuild_phrase_index(self) -> None:
        idx: dict[str, tuple[str, str, str]] = {}
        for organ, locs in self.locations_by_organ.items():
            for canon_loc, meta in locs.items():
                uid = meta.get("uberon_id", "")
                idx[canon_loc.lower()] = (organ, canon_loc, uid)
                for al in meta.get("aliases", []):
                    al_clean = al.strip().lower()
                    if len(al_clean) >= 4:
                        idx[al_clean] = (organ, canon_loc, uid)
        self.location_phrase_index = idx


def parse_uberon_obo(obo_path: Path) -> dict[str, OntologyTerm]:
    """Parse OBO Foundry `uberon_basic.obo` into structured OntologyTerm objects."""
    terms: dict[str, OntologyTerm] = {}
    cur: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal cur
        if cur and cur.get("id", "").startswith("UBERON:") and cur.get("name"):
            term = OntologyTerm(
                uberon_id=cur["id"],
                name=cur["name"],
                definition=cur.get("def", ""),
                synonyms=cur.get("synonyms", []),
                parents_part_of=cur.get("part_of", []),
                parents_is_a=cur.get("is_a", []),
                is_obsolete=cur.get("is_obsolete", False),
            )
            terms[term.uberon_id] = term
        cur = None

    with obo_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line == "[Term]":
                flush()
                cur = {"synonyms": [], "part_of": [], "is_a": [], "is_obsolete": False}
            elif line.startswith("[") and line.endswith("]"):
                flush()
            elif cur is None or not line:
                continue
            elif line.startswith("id: "):
                cur["id"] = line[4:].strip()
            elif line.startswith("name: "):
                cur["name"] = line[6:].strip()
            elif line.startswith("def: "):
                m = re.match(r'^def:\s+"([^"]*)"', line)
                if m:
                    cur["def"] = m.group(1)
            elif line == "is_obsolete: true":
                cur["is_obsolete"] = True
            elif line.startswith("synonym: "):
                m = _SYN_RE.match(line)
                if m and m.group(2) in ("EXACT", "RELATED"):
                    cur["synonyms"].append(m.group(1))
            elif line.startswith("relationship: part_of "):
                m = _REL_RE.match(line)
                if m:
                    cur["part_of"].append(m.group(1))
            elif line.startswith("is_a: "):
                m = _ISA_RE.match(line)
                if m:
                    cur["is_a"].append(m.group(1))
    flush()
    return {k: v for k, v in terms.items() if not v.is_obsolete}


def _build_children_map(terms: dict[str, OntologyTerm]) -> dict[str, list[str]]:
    children: dict[str, list[str]] = defaultdict(list)
    for tid, term in terms.items():
        for p in term.parents_part_of:
            if p in terms:
                children[p].append(tid)
    return children


def _is_clean_anatomical_label(name: str) -> bool:
    bad = (
        "epithelium", "cell", "neuron", "mesenchyme", "embryo", "primordium",
        "anlage", "bud", "developing", "adult ", "larva", "zone of", "layer of",
        "subdivision of", "obsolete", "mouse", "fish", "avian", "amphibian",
        "endothelium", "stroma", "secretion", "fluid", "tissue of",
    )
    low = name.lower()
    if len(low) < 4 or len(low) > 52:
        return False
    return not any(b in low for b in bad)


def build_anatomy_ontology(obo_path: Path, max_depth: int = 2, max_children_per_organ: int = 45) -> AnatomyOntology:
    """Build SAMe's ontology-grounded anatomy dictionary directly from real Uberon `basic.obo`."""
    terms = parse_uberon_obo(obo_path)
    children_map = _build_children_map(terms)

    # Exact lowercase name/synonym -> uberon_id lookup
    name_to_id: dict[str, str] = {}
    for tid, t in terms.items():
        name_to_id.setdefault(t.name.lower(), tid)
        for syn in t.synonyms:
            name_to_id.setdefault(syn.lower(), tid)

    organ_uberon_ids: dict[str, str] = {}
    organ_aliases: dict[str, list[str]] = {}
    locations_by_organ: dict[str, dict[str, dict[str, Any]]] = {}
    matched_uberon_locs = 0

    for organ, (seed_id, seed_aliases) in CORE_ORGAN_UBERON_SEEDS.items():
        organ_uberon_ids[organ] = seed_id if seed_id in terms else ""
        aliases = set(a.lower() for a in seed_aliases)
        if seed_id in terms:
            aliases.add(terms[seed_id].name.lower())
            for syn in terms[seed_id].synonyms[:8]:
                if len(syn) >= 4:
                    aliases.add(syn.lower())
        organ_aliases[organ] = sorted(aliases)

        locs: dict[str, dict[str, Any]] = {}

        # 1) Curated ultrasound subregions, cross-linked to official Uberon IDs where available
        for canon_loc, al_list in ULTRASOUND_SUBREGION_ALIASES.get(organ, {}).items():
            uid = name_to_id.get(canon_loc.lower(), "")
            if not uid:
                for al in al_list:
                    uid = name_to_id.get(al.lower(), "")
                    if uid:
                        break
            if uid:
                matched_uberon_locs += 1
            locs[canon_loc] = {
                "uberon_id": uid,
                "aliases": sorted({a.lower().strip() for a in al_list if a.strip()}),
                "source": "uberon+us_subregion" if uid else "us_subregion",
            }

        # 2) Direct `part_of` descendants from Uberon up to `max_depth`
        if seed_id in terms:
            q: deque[tuple[str, int]] = deque([(seed_id, 0)])
            visited = {seed_id}
            added = 0
            while q and added < max_children_per_organ:
                cur_id, depth = q.popleft()
                if depth >= max_depth:
                    continue
                for cid in children_map.get(cur_id, []):
                    if cid in visited:
                        continue
                    visited.add(cid)
                    cterm = terms[cid]
                    if _is_clean_anatomical_label(cterm.name):
                        cname = cterm.name.lower()
                        # For left/right kidney, preserve laterality label when not already present
                        if cname not in locs:
                            syns = [s.lower() for s in cterm.synonyms[:4] if _is_clean_anatomical_label(s)]
                            locs[cname] = {
                                "uberon_id": cid,
                                "aliases": sorted({cname, *syns}),
                                "source": "uberon_part_of",
                            }
                            matched_uberon_locs += 1
                            added += 1
                    q.append((cid, depth + 1))

        locations_by_organ[organ] = locs

    ont = AnatomyOntology(
        organ_uberon_ids=organ_uberon_ids,
        organ_aliases=organ_aliases,
        locations_by_organ=locations_by_organ,
        total_uberon_terms_parsed=len(terms),
        total_matched_uberon_locations=matched_uberon_locs,
    )
    ont._rebuild_phrase_index()
    return ont
