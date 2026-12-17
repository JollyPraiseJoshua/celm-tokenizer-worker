#!/usr/bin/env python3
"""Prepare an isolated QA-only experimental-learning v2-A dataset.

Read-only Supabase extraction. Only the approved QA pilot dataset is queried;
the reserved 101-record evaluation dataset is never queried.
"""
from __future__ import annotations
import hashlib, json, os, re, unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from supabase import create_client
from tokenizers import Tokenizer

PROJECT_URL=os.environ["SUPABASE_URL"]
SERVICE_KEY=os.environ["SUPABASE_SERVICE_ROLE_KEY"]
TOKENIZER_PATH=Path("tokenizer-artifact/celm-tokenizer.json")
OUT=Path("experimental-learning-v2a-output")
SOURCE_DATASET="05ed0fa6-6e6f-42ad-80d9-415c87abbc8f"
TARGET=400
TRAIN_TARGET=320
VALID_TARGET=80
MAX_SEQ=128
SEED="celm-experimental-learning-v2a-20261217"
CURATED_REPAIRS = {
"d8e38de4-877b-40a9-b254-3f261bf95ba8": ("Describe a sensible method for asynchronous programming.", "Use asynchronous functions with async/await or promises. Start independent tasks without blocking, wait for results when needed, handle rejected operations explicitly, and do not assume tasks finish in the order they were started."),
"fb52c15b-1052-43fb-8084-5fa7aeed5463": ("How should uncertainty be communicated in evidence evaluation?", "Separate direct observations from estimates, state assumptions and missing information, and describe how uncertainty could affect the conclusion. Match the strength of the claim to the quality of the evidence, and update the conclusion when stronger evidence becomes available."),
"43e6eaaa-7836-42c9-91f7-d112778b6987": ("Why is machine learning evaluation important?", "Evaluation measures how well a model performs on data it did not train on. A separate test set, suitable metrics, error analysis and subgroup checks help reveal overfitting, weaknesses and unequal performance before deployment."),
"8bf1a00e-5d3a-4b90-b10a-0ffa53ad9a28": ("Why is community health important when solving a real problem?", "Community health matters because living conditions, disease prevention, access to healthcare and social support affect people's ability to stay well. Involving local residents helps identify practical needs and whether benefits and risks are distributed fairly."),
"ce631a57-91e3-4b00-9b33-311b35cbb659": ("What should a beginner understand before using entrepreneurial experimentation?", "An entrepreneurial experiment tests an uncertain business assumption with limited time and resources. State the assumption, identify the people affected, choose a small test, and decide in advance what observations would support or weaken the idea. Distinguish actual customer behaviour from compliments or hypothetical interest."),
"d1dd7846-22a4-4bdd-a4dc-fc25cb2985b7": ("How should risks related to metadata standards be managed?", "Define required metadata fields, formats, units, identifiers, provenance and ownership. Check for missing, inconsistent or ambiguous values, document changes, control who can edit standards, and test whether records remain interpretable when exchanged between systems."),
"13222d60-3a6e-45a5-aad0-cc721adcf947": ("How can a team improve its practice of market research?", "Define the decision the research must inform, identify the target customer group, and select methods suited to the question. Recruit representative participants, use neutral questions, distinguish reported preferences from observed behaviour, and document sampling limits."),
"39bf3b8f-7099-4ada-8917-80f971c31eaa": ("How can a team improve its practice of personal budgeting?", "Record income and spending over a consistent period, separate essential and discretionary costs, and include irregular expenses and debt payments. Compare actual spending with the plan, identify causes of differences, and adjust realistic priorities."),
"73cab586-90f7-40fb-84af-c99b27a10a85": ("How can a team improve its practice of identifying logical fallacies?", "Examine the premises and the link between each premise and the conclusion. Look for errors such as attacking the speaker instead of the argument, treating correlation as causation, or assuming one example proves a general rule. Explain why the reasoning fails."),
"aa664b41-d05e-435c-a882-ac9feca3c29e": ("What is formative assessment?", "Formative assessment is the ongoing collection of evidence about learners' understanding during instruction. A teacher uses that evidence to identify misconceptions, give feedback and adjust teaching before the end of the learning period."),
"6f77e5e6-7065-49ff-be1e-ec461d650a12": ("What does first-aid readiness involve?", "First-aid readiness means being prepared to respond safely to an injury or sudden illness. It includes knowing how to contact emergency services, keeping suitable supplies available, understanding the limits of one's training, and following current local first-aid guidance."),
"562d4161-dd28-4be2-9133-0dc3d1e92337": ("How can someone recognize a poor approach to pure functions?", "A function is not pure if the same inputs can produce different outputs because it reads changing external state, or if calling it causes side effects such as modifying a global variable or writing to a file. Pure functions depend only on their inputs and return a result without changing external state."),
"84d89a60-2001-43dc-b06b-6fc3f8774013": ("What is a common mistake when learning heat transfer?", "A common mistake is treating conduction, convection and radiation as interchangeable or assuming only one mechanism can occur. Conduction transfers energy through material contact, convection involves fluid motion, and radiation transfers energy by electromagnetic waves; more than one mechanism can operate at the same time."),
"e3e88f54-1aeb-4b03-b0f3-de941edd3686": ("What information is useful for small-scale irrigation?", "Useful information includes the water source and its seasonal reliability, flow rate, crop water needs, soil type, field slope, irrigation method, energy and maintenance costs, and local water-use rules."),
"dd0fb118-de86-4ad3-9df4-09dd660dd176": ("What information should be recorded for water point maintenance?", "Record the water point's location and type, inspection dates, condition of the source and fittings, water-quality results where required, faults reported, repairs completed, spare parts used, downtime and responsible personnel."),
"cd9dae02-540a-491b-8251-c8434b3ec3a2": ("Give a short checklist for good practice in GIS mapping and spatial data quality.", "For reliable GIS mapping, use an appropriate coordinate reference system, check positional accuracy and attribute completeness, record the source and date of each layer, use a suitable scale, validate geometry and attributes, and protect sensitive location information."),
"c5e41203-778b-4635-8602-818a6a545d2e": ("How should evidence be used when studying risk assessment?", "Use evidence to identify hazards, estimate how likely and severe resulting harm could be, and compare possible controls. Record assumptions and uncertainty, prioritize controls that reduce risk at its source, and review the assessment when conditions change."),
"57e39f20-f2b7-4920-911b-db4c4344e293": ("How should evidence be used when studying ratios in recipes?", "Use the ingredient quantities as the starting ratio. To change serving size, divide the new quantity by the original quantity to find one scale factor, then multiply every ingredient by that factor and keep units consistent."),
"a5b2bc04-e196-4644-a1be-cfb9b7b7fc21": ("Give a practical way to apply financial literacy.", "Track income, essential expenses, debt payments and savings over time. Compare actual cash flow with a realistic budget, understand interest and fees before borrowing, set an achievable savings goal, and consider risk and time horizon before making financial decisions."),
"a661e335-9563-44eb-a73c-e84c154e4425": ("Why is community health communication important?", "Clear community health communication helps people understand health risks and make informed decisions. Use plain language, trusted local channels, culturally appropriate examples and actionable guidance, then gather feedback to check whether messages are understood and reach the groups who need them."),
"260cc11b-44df-436e-924e-499647103f04": ("Describe a sensible method for learning cell structure.", "Study the main cell structures by linking each organelle to its function. Compare plant and animal cells, identify structures they share and those that differ, and use labelled diagrams or microscope observations to check understanding."),
"020892e6-8ab4-420f-92be-ec8594d3c808": ("Give an example of a practical improvement involving responsible recommendation systems.", "A video service can test whether its recommendations repeatedly show users only a narrow category of content. It can measure relevance and diversity, give users controls to reset or adjust recommendations, and check for harmful feedback loops and unequal effects before deploying a change."),
"3dcfdf29-eec7-4ab2-a55c-9b5f5e3b8c7a": ("How should risks related to technical documentation be managed?", "Keep technical documentation accurate, versioned and consistent with the actual system. Identify risks such as missing setup steps, outdated dependencies, unsafe examples or unclear recovery instructions; assign an owner, review changes, test instructions with a new user, and update documentation when the system changes.")
}


def norm(s:str)->str:
    return re.sub(r"\s+"," ",unicodedata.normalize("NFC",s).strip()).casefold()

def parse(text:str):
    m=re.fullmatch(r"\s*Question:\s*(.*?)\s*Answer:\s*(.*?)\s*",text,re.S|re.I)
    if not m: return None
    q,a=m.group(1).strip(),m.group(2).strip()
    if not q or not a or len(q)<12 or len(q)>260 or len(a)<35 or len(a)>900: return None
    if len(a.split())<7 or len(a.split())>130: return None
    if re.search(r"(?:\b(?:TODO|placeholder|lorem ipsum)\b|\[insert|as an ai language model)",a,re.I): return None
    if len(set(norm(a).split()))<5: return None
    return q,a

def fetch_rows():
    client=create_client(PROJECT_URL,SERVICE_KEY)
    rows=[]; offset=0; page=1000
    while True:
        res=(client.schema("celm").from_("training_examples")
             .select("id,dataset_id,text_content,content_type,review_status,quality_status")
             .eq("dataset_id",SOURCE_DATASET).eq("review_status","approved")
             .eq("quality_status","passed").in_("content_type",["qa","instruction_qa"])
             .order("id").range(offset,offset+page-1).execute())
        part=res.data or []; rows.extend(part)
        print(f"Read approved source rows: {len(rows)}",flush=True)
        if len(part)<page: break
        offset+=page
    return rows

def main():
    if not TOKENIZER_PATH.is_file(): raise RuntimeError("Verified tokenizer v0.3 missing.")
    tok=Tokenizer.from_file(str(TOKENIZER_PATH))
    if tok.get_vocab_size()!=32000: raise RuntimeError("Tokenizer vocabulary mismatch.")
    rows=fetch_rows()
    candidates=[]
    seen=set()
    rejected={"format":0,"length_or_quality":0,"duplicate":0,"context":0}
    for r in rows:
        parsed=parse(r.get("text_content") or "")
        if not parsed:
            rejected["format"]+=1; continue
        q,a=parsed
        q=q.replace("\\n", " ").strip()
        if r["id"] in CURATED_REPAIRS:
            q,a=CURATED_REPAIRS[r["id"]]
        key=(norm(q),norm(a))
        if key in seen:
            rejected["duplicate"]+=1; continue
        prompt="CELM|Q:"+q+"|A:"
        pids=tok.encode(prompt).ids; aids=tok.encode(a).ids
        if len(pids)<2 or len(pids)+len(aids)+1>MAX_SEQ:
            rejected["context"]+=1; continue
        seen.add(key)
        digest=hashlib.sha256((SEED+"|"+r["id"]).encode()).hexdigest()
        candidates.append({"source_id":r["id"],"source_dataset_id":r["dataset_id"],
          "source_content_type":r["content_type"],"prompt":q,"completion":a,
          "review_action":"manually_corrected" if r["id"] in CURATED_REPAIRS else "screened_no_change",
          "prompt_tokens":len(pids),"completion_tokens":len(aids),"stable_order":digest})
    candidates.sort(key=lambda x:x["stable_order"])
    selected=[]
    for item in candidates:
        qn=norm(item["prompt"])
        # Reject near-duplicate questions globally before making the split.
        if any(SequenceMatcher(None,qn,norm(x["prompt"])).ratio()>=0.93 for x in selected):
            rejected["duplicate"]+=1; continue
        selected.append(item)
        if len(selected)==TARGET: break
    if len(selected)<TARGET:
        raise RuntimeError(f"Only {len(selected)} high-quality, context-fitting unique QA records found; target is {TARGET}. Refusing to train on a smaller set.")
    # Stable stratified 80/20 split by source content type.
    groups={}
    for x in selected: groups.setdefault(x["source_content_type"],[]).append(x)
    train=[]; valid=[]
    for group in groups.values():
        group.sort(key=lambda x:x["stable_order"])
        n=max(1,round(len(group)*0.2))
        valid.extend(group[:n]); train.extend(group[n:])
    # Correct exact target sizes deterministically if strata rounding differs.
    train.sort(key=lambda x:x["stable_order"]); valid.sort(key=lambda x:x["stable_order"])
    if len(valid)>VALID_TARGET:
        moved=valid[VALID_TARGET:]; valid=valid[:VALID_TARGET]; train.extend(moved)
    elif len(valid)<VALID_TARGET:
        move=train[:VALID_TARGET-len(valid)]; train=train[len(move):]; valid.extend(move)
    if len(train)!=TRAIN_TARGET or len(valid)!=VALID_TARGET:
        raise RuntimeError(f"Unexpected split: train={len(train)}, validation={len(valid)}")
    def clean(x):
        return {k:x[k] for k in ("source_id","source_dataset_id","source_content_type","prompt","completion","prompt_tokens","completion_tokens","review_action")}
    train=[clean(x) for x in train]; valid=[clean(x) for x in valid]
    OUT.mkdir(parents=True,exist_ok=True)
    for name,data in (("train.jsonl",train),("validation.jsonl",valid)):
        (OUT/name).write_text("".join(json.dumps(x,ensure_ascii=False)+chr(10) for x in data),encoding="utf-8")
    report={"experiment":"CELM experimental learning v2-A","status":"prepared_not_trained",
      "capability":"natural-language question answering; source includes qa and instruction_qa records in question-answer format",
      "source":{"dataset_id":SOURCE_DATASET,"approved_records_read":len(rows),
        "query_filters":["review_status=approved","quality_status=passed","content_type in (qa,instruction_qa)"],
        "reserved_101_evaluation_dataset_queried":False},
      "dataset":{"total":len(selected),"training":len(train),"validation":len(valid),
        "train_by_content_type":{k:sum(x["source_content_type"]==k for x in train) for k in sorted(set(x["source_content_type"] for x in train))},
        "validation_by_content_type":{k:sum(x["source_content_type"]==k for x in valid) for k in sorted(set(x["source_content_type"] for x in valid))},
        "max_sequence_tokens":MAX_SEQ,"truncated_completions":0,"prompt_completion_alignment":"CELM|Q:<question>|A:<complete answer>",\n        "review_actions":{"manually_corrected":sum(x["review_action"]=="manually_corrected" for x in selected),"screened_no_change":sum(x["review_action"]=="screened_no_change" for x in selected)}},
      "rejections":rejected,"tokenizer":{"version":"celm-byte-bpe-0.3","vocab_size":tok.get_vocab_size(),"retrained":False},
      "isolation":{"supabase_writes":False,"main_corpus_modified":False,"base_checkpoint_modified":False,
        "retrieval_control_records_included":False,"reserved_101_evaluation_records_used":False,"corrections_written_to_source":False},
      "records":[{"source_id":x["source_id"],"split":"train"} for x in train]+[{"source_id":x["source_id"],"split":"validation"} for x in valid]}
    (OUT/"preparation-report.json").write_text(json.dumps(report,indent=2)+chr(10),encoding="utf-8")
    print(json.dumps({"result":"success","training":len(train),"validation":len(valid),
      "source_rows_read":len(rows),"rejections":rejected,"status":"prepared_not_trained"},indent=2),flush=True)

if __name__=="__main__": main()
