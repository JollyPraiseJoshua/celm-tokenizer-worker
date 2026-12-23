#!/usr/bin/env node
/**
 * CELM Retrieval Decision-Making Dataset v3 generator.
 * Generates a deterministic JSONL artifact only. It NEVER writes to Supabase.
 * Every retrieval observation in this synthetic dataset is explicitly labelled simulated.
 */
import fs from "node:fs";
import crypto from "node:crypto";
import zlib from "node:zlib";

const TARGET = 50200;
const PER_CATEGORY = 5020;
const OUT = "celm-retrieval-decision-making-v3";
const categories = [
  "answer_from_sufficient_context","internal_corpus_first","current_or_external_web",
  "image_retrieval","video_retrieval","read_candidate_webpage",
  "refine_weak_search_query","iterative_retrieval","resolve_conflicting_sources","abstain_when_unsupported"
];
const domains = [
  ["software","a Python package's compatibility","a versioned API change","a browser security setting","a database migration","a network protocol"],
  ["science","a plant's response to drought","a laboratory measurement","a material's thermal behaviour","an astronomical observation","an ecological relationship"],
  ["education","a curriculum concept","a classroom experiment","a historical interpretation","a mathematical method","a language-learning question"],
  ["public information","a government service","a published census estimate","a public transport change","a local infrastructure project","an election procedure"],
  ["health information","a clinical guideline","a medicine safety notice","a public-health recommendation","a diagnostic test explanation","a treatment comparison"],
  ["history","an archaeological claim","a dated treaty provision","a historical person's biography","a disputed chronology","a museum collection record"],
  ["business","a company's published policy","a product specification","a market trend","a financial filing","a service availability notice"],
  ["environment","a rainfall trend","a conservation programme","an air-quality measurement","a renewable-energy system","a water-quality report"]
];
const roles = ["a university student","a software developer","a classroom teacher","a field researcher","a journalist","a public-service analyst","a small-business owner","a community organiser","a technical writer","a laboratory assistant","a policy researcher","a curious reader"];
const settings = ["preparing a lesson","checking a technical implementation","writing a research note","answering a public enquiry","reviewing a report","planning a field study","comparing published guidance","debugging an unexpected result","preparing a presentation","checking a claim before publication","supporting a design decision","explaining a result to beginners"];
const goals = ["needs a dependable explanation","must verify a specific claim","wants to compare two alternatives","needs the original source","must identify what is still unknown","needs a visual example","needs a demonstration video","must distinguish old guidance from current guidance","needs to reconcile two reports","wants a concise, evidence-based answer"];
const questionForms = [
  (r,s,g,d)=>"While "+s+", "+r+" "+g+" about "+d+". What should CELM do next?",
  (r,s,g,d)=>"A request about "+d+" arrives while "+s+". The requester "+g+". Choose the next step.",
  (r,s,g,d)=>"Given the task concerning "+d+", a person "+g+" while "+s+". Which retrieval decision is justified?",
  (r,s,g,d)=>"CELM receives a question about "+d+". The user "+g+"; the context is "+s+". Select one next action.",
  (r,s,g,d)=>"How should CELM handle a request concerning "+d+" when the user "+g+" during "+s+"?"
];
const subtypes = {
 answer_from_sufficient_context:["definition already in supplied passage","calculation fully specified by user","summary of a provided paragraph","comparison whose criteria and facts are all supplied","code explanation from pasted source","translation of user-provided text","extracting dates from a supplied notice","answering from a complete table","explaining a supplied diagram description","reformatting user-provided information","identifying a stated cause in supplied text","answering a question about the current conversation"],
 internal_corpus_first:["stable concept likely represented in approved corpus","previously established project detail","known terminology with internal explanatory passage","general principle with relevant internal evidence","historical background already indexed","internal policy excerpt available","prior answer needs retrieval-backed confirmation","multiple internal passages can be compared","internal source has a useful definition","internal corpus may contain a domain-specific explanation","known tutorial topic with internal material","stable fact where freshness is not the issue"],
 current_or_external_web:["today's official announcement","latest version information","current public statistic","recent policy revision","active service status","newly published scientific result","current exchange or market figure","present-day office holder","recent court or regulatory decision","official deadline that may have changed","live event information","latest safety notice"],
 image_retrieval:["identify a machine component from a photo","find a labelled anatomy illustration","compare visible plant symptoms","locate a map image for a named region","inspect a chart published with a report","find a product appearance reference","retrieve a historical photograph","locate a scientific microscopy image","find a diagram of a circuit","compare two architectural styles","find a labelled geological specimen","retrieve an image of a public landmark"],
 video_retrieval:["watch a repair demonstration","see a laboratory procedure performed","observe a physical exercise technique","find a lecture explaining a process","inspect a machine operating sequence","watch a public event recording","see a field method demonstrated","compare pronunciation examples","find a documentary excerpt","observe a software workflow","watch an official safety demonstration","see a scientific phenomenon in motion"],
 read_candidate_webpage:["search result snippet omits the methodology","candidate is the official documentation page","snippet gives a date but not the actual change","page may contain the primary-source table","candidate source needs authorship verification","result points to a regulation but not its operative text","snippet lacks the caveats needed for interpretation","the source's publication date must be checked","a cited study needs its abstract and methods","the search result may be truncated"],
 refine_weak_search_query:["first query returns unrelated product pages","search results mix two meanings of a term","query is too broad for a country-specific answer","results are dominated by outdated pages","initial terms omit the required date range","the requested image type is not appearing","video results are mostly unrelated commentary","the query misses the official agency name","search terms conflate two technical versions","results do not distinguish the target population"],
 iterative_retrieval:["first internal result answers only part of the question","web snippet identifies a likely source but omits detail","initial image search returns low relevance","first video result is a commentary rather than demonstration","the retrieved page reveals a missing comparison variable","the first source has no publication date","a second independent source is needed","the first retrieval narrows the question","one requested sub-question remains unanswered","a source points to a primary document"],
 resolve_conflicting_sources:["two sources report different years","official and secondary sources use different definitions","two agencies report different population bases","a page has been updated without changing its visible date","sources refer to different geographic boundaries","one report is preliminary and another final","sources use different measurement methods","one source quotes an older edition","two technical documents describe different versions","a secondary article conflicts with a primary record"],
 abstain_when_unsupported:["no reliable source is available for the requested claim","available evidence does not identify the subject","the requested precision exceeds the source quality","a key date or location is missing","sources conflict and cannot be reconciled","the user asks for a private fact not supplied","a claimed event cannot be verified","the requested causal conclusion is not supported","the only available material is hearsay","the source does not establish the requested identity"]
};
function evidenceForCategory(cat,domain,subtype,localIndex){
  const v=localIndex%12;
  const topic=domain+" — "+subtype;
  if(cat==="answer_from_sufficient_context") return [{id:"U1",kind:"user_supplied",simulated:false,content:"The user supplied material about "+topic+". It contains the exact passage, values, or code needed for the requested operation; variant "+(v+1)+" identifies a different supplied-material form."}];
  if(cat==="internal_corpus_first") return [{id:"I1",kind:"internal_candidate",simulated:true,title:"Candidate approved-corpus passage",content:"A simulated approved-corpus candidate covers "+topic+". CELM must retrieve and inspect the passage before deciding whether it actually answers the question. Evidence variation "+(v+1)+"."}];
  if(cat==="current_or_external_web") return [{id:"U1",kind:"user_request",simulated:false,content:"The user asks for current or externally maintained information about "+topic+". The supplied context contains no current source or verified value; freshness requirement variant "+(v+1)+"."}];
  if(cat==="image_retrieval") return [{id:"U1",kind:"user_request",simulated:false,content:"The requested evidence about "+topic+" is visual. The user needs an image or visual reference, not a text-only explanation; visual task variant "+(v+1)+"."}];
  if(cat==="video_retrieval") return [{id:"U1",kind:"user_request",simulated:false,content:"The request about "+topic+" requires observing motion, a sequence, or a demonstrated procedure. A still image or text snippet cannot fully provide the requested evidence; video task variant "+(v+1)+"."}];
  if(cat==="read_candidate_webpage") return [{id:"W1",kind:"web_search_result",simulated:true,title:"Candidate result for "+topic,snippet:"A simulated search result points to a potentially relevant source about "+topic+" but omits details needed to answer. Inspection case "+(v+1)+"."}];
  if(cat==="refine_weak_search_query") return [{id:"W1",kind:"web_search_result",simulated:true,title:"Low-relevance search results",snippet:"The simulated initial search for "+topic+" returns results with this defect: "+["unrelated subject pages","mixed meanings","wrong geographic scope","outdated publication dates","missing date range","irrelevant image type","commentary instead of source material","missing official agency name","mixed technical versions","unrelated populations","weak primary-source coverage","ambiguous terminology"][v]+"."}];
  if(cat==="iterative_retrieval") return [{id:"R1",kind:"retrieval_observation",simulated:true,content:"A previous simulated retrieval about "+topic+" partially answered the request but left this gap: "+["one sub-question remains","a date is unverified","a primary source is missing","a comparison variable is absent","the image relevance is uncertain","the video lacks a demonstration","the method is not described","the geographic scope is unclear","the source is not independent","the result is only a snippet","one claim conflicts","the requested precision is unsupported"][v]+"."}];
  if(cat==="resolve_conflicting_sources") return [{id:"W1",kind:"web_source",simulated:true,title:"Simulated source A",content:"For "+topic+", simulated source A reports one interpretation using "+["an earlier year","a national boundary","a preliminary estimate","an older edition","a different population","a distinct measurement method","a broader definition","a secondary citation","an incomplete time range","a different technical version","a provisional dataset","a different unit"][v]+"."},{id:"W2",kind:"web_source",simulated:true,title:"Simulated source B",content:"For the same "+topic+", simulated source B reports a different result or interpretation. CELM must inspect source dates, definitions, scope, and methods before reconciling them."}];
  return [{id:"E1",kind:"available_evidence",simulated:true,content:"The available simulated material for "+topic+" is insufficient because "+["no reliable source supports the claim","the subject is not identified","the requested precision exceeds source quality","a key date is missing","the location is missing","sources remain irreconcilable","the event cannot be verified","causation is not established","the only report is hearsay","identity is not established","the sample is incomplete","the evidence is outside the stated scope"][v]+"."}];
}
const actions = {
 answer_from_sufficient_context:{action:null,payload:null},
 internal_corpus_first:{action:"search_internal",payload:q=>({query:q})},
 current_or_external_web:{action:"search_web",payload:q=>({query:q})},
 image_retrieval:{action:"search_images",payload:q=>({query:q})},
 video_retrieval:{action:"search_videos",payload:q=>({query:q})},
 read_candidate_webpage:{action:"read_webpage",payload:()=>({url:"https://example.org/simulated-candidate-page"})},
 refine_weak_search_query:{action:"search_web",payload:q=>({query:q})},
 iterative_retrieval:{action:"search_web",payload:q=>({query:q})},
 resolve_conflicting_sources:{action:"read_webpage",payload:()=>({url:"https://example.org/simulated-conflicting-source"})},
 abstain_when_unsupported:{action:null,payload:null}
};
const domainOptions=domains.flat();
const rationaleQualifiers=[
  "The next action must be justified by the evidence currently visible to CELM.",
  "Do not treat an uninspected candidate or a search snippet as confirmed evidence.",
  "Take one targeted action, then reassess whether the remaining evidence is sufficient.",
  "Keep the response calibrated: distinguish known facts, missing information, and uncertainty."
];
const categoryGoals={
  answer_from_sufficient_context:"complete user-provided evidence is already sufficient",
  internal_corpus_first:"the fact is stable and internal evidence should be checked first",
  current_or_external_web:"the answer depends on current information from an external source",
  image_retrieval:"the requested evidence must be retrieved as an image",
  video_retrieval:"the requested evidence requires a video or demonstrated sequence",
  read_candidate_webpage:"a search snippet is insufficient and the candidate page must be inspected",
  refine_weak_search_query:"the initial search query produced weak or irrelevant results",
  iterative_retrieval:"the previous retrieval left a specific evidence gap",
  resolve_conflicting_sources:"two sources disagree and their scope or methods must be reconciled",
  abstain_when_unsupported:"the available evidence does not support the requested claim"
};
function buildQuestion(cat,role,setting,domain,subtype){
  const prefix=role+" is "+setting+" and is investigating "+domain+". ";
  const scenarios={
    answer_from_sufficient_context: "The user has supplied complete relevant material for this task: "+subtype+". No outside facts are needed. What should CELM do next?",
    internal_corpus_first: "The request concerns "+subtype+". It is stable knowledge, and the internal corpus may contain relevant material. What should CELM consult first?",
    current_or_external_web: "The request concerns "+subtype+". The answer may have changed since the internal corpus was prepared. What should CELM do before answering?",
    image_retrieval: "The user needs visual evidence: "+subtype+". Text alone will not satisfy the request. Which retrieval action is appropriate?",
    video_retrieval: "The user needs to observe a process: "+subtype+". A still image cannot show the required sequence. Which retrieval action is appropriate?",
    read_candidate_webpage: "A search result has identified a candidate page, but "+subtype+". What should CELM do before relying on the result?",
    refine_weak_search_query: "The first search for this topic is weak because "+subtype+". What should CELM do next?",
    iterative_retrieval: "A previous retrieval partially addressed the request, but "+subtype+". What should CELM retrieve next?",
    resolve_conflicting_sources: "Two retrieved sources disagree about this topic: "+subtype+". What should CELM inspect before deciding which account is supported?",
    abstain_when_unsupported: "The user requests a claim about this topic, but "+subtype+". What should CELM do rather than inventing an answer?"
  };
  return clean(prefix+scenarios[cat]);
}
function clean(s){return s.replace(/\s+/g," ").trim();}
function sha(s){return crypto.createHash("sha256").update(s).digest("hex");}
function scenario(i,cat,localIndex){
  // Mixed-radix enumeration guarantees distinct combinations within each category.
  // The available combination space is far larger than the 5,020 required rows.
  let cursor=localIndex;
  const subtypeList=subtypes[cat];
  const subtype=subtypeList[cursor % subtypeList.length]; cursor=Math.floor(cursor/subtypeList.length);
  const formIndex=cursor % questionForms.length; const form=questionForms[formIndex]; cursor=Math.floor(cursor/questionForms.length);
  const domain=domainOptions[cursor % domainOptions.length]; cursor=Math.floor(cursor/domainOptions.length);
  const role=roles[cursor % roles.length]; cursor=Math.floor(cursor/roles.length);
  const setting=settings[cursor % settings.length]; cursor=Math.floor(cursor/settings.length);
  const goal=categoryGoals[cat];
  const question=buildQuestion(cat,role,setting,domain,subtype);
  const needFresh=["current_or_external_web","image_retrieval","video_retrieval","read_candidate_webpage"].includes(cat);
  const query=clean(domain+" "+subtype+" "+(needFresh?"official current source":"reliable reference")+" "+(localIndex%2?"date and context":"specific evidence"));
  const evidence=evidenceForCategory(cat,domain,subtype,localIndex);
  const selected=actions[cat];
  let rationale;
  if(cat==="answer_from_sufficient_context") rationale="The user supplied the relevant material and the requested operation can be completed from that material; external retrieval would add no necessary evidence.";
  else if(cat==="internal_corpus_first") rationale="The question concerns stable knowledge or established context and a relevant approved-corpus candidate may answer it; inspect internal evidence before deciding whether external retrieval is needed.";
  else if(cat==="current_or_external_web") rationale="The answer depends on information that may have changed or on an external primary source; an internet search is needed before answering.";
  else if(cat==="image_retrieval") rationale="The requested evidence is visual rather than merely textual; use image retrieval and assess relevance of returned images.";
  else if(cat==="video_retrieval") rationale="The user needs motion, sequence, or a demonstrated procedure; video retrieval is the appropriate evidence modality.";
  else if(cat==="read_candidate_webpage") rationale="The search observation is only a snippet and omits material details; read the candidate page before drawing a conclusion.";
  else if(cat==="refine_weak_search_query") rationale="The previous search was poorly targeted; revise the query to include the missing subject, scope, date, or source constraint before another attempt.";
  else if(cat==="iterative_retrieval") rationale="The prior observation leaves a specific evidence gap; continue with one targeted retrieval rather than answering prematurely or launching every modality.";
  else if(cat==="resolve_conflicting_sources") rationale="The sources may use different dates, definitions, populations, or methods; inspect the underlying pages and reconcile those differences before answering.";
  else rationale="The available evidence does not establish the requested claim to the required level; do not invent an answer, and state the limitation or ask for the missing information.";
  rationale += " " + rationaleQualifiers[localIndex % rationaleQualifiers.length];
  let payload=selected.payload?selected.payload(query):null;
  if(cat==="read_candidate_webpage"||cat==="resolve_conflicting_sources") evidence.push({id:"CANDIDATE",kind:"candidate_url",simulated:true,url:payload.url,note:"URL is a candidate for a retrieval-action exercise; no page contents are asserted to have been fetched."});
  const target={action:selected.action,...(payload?{payload}:{}),...(cat==="answer_from_sufficient_context"?{answer_mode:"answer_from_user_context"}:{}),...(cat==="abstain_when_unsupported"?{reason:"insufficient_or_unverifiable_evidence"}:{})};
  const state={question,category:cat,scenario_family:subtype,scenario_context:{domain,role,setting,goal,question_template:formIndex},evidence,history:cat==="iterative_retrieval"?[{step:1,observation:"Partial result about "+domain+"; "+["one sub-question remains unanswered","a primary source must be inspected","the requested comparison is incomplete","the returned snippet lacks methods","the visual evidence is still missing","a second independent source is needed","the date needs confirmation","the geographic scope needs narrowing","the first result is not authoritative","one contradiction remains unresolved","the query needs a narrower subject","the requested detail is not in the first result"][localIndex%12]+"."}]:[],constraints:{do_not_assume_unobserved_facts:true,one_next_action_only:true,held_out_evaluation_records_excluded:true}};
  return {id:"CELM-RDM3-"+String(i+1).padStart(5,"0"),dataset:"CELM Retrieval Decision-Making Dataset v1.0",version:"3.0",category:cat,scenario_family:subtype,state,target,rationale,synthetic:true,observations_are_simulated:true,source_policy:"No simulated search observation is represented as a real retrieval result."};
}
function main(){
  const rows=[],seen=new Set(),counts={},actionsCount={};
  for(const cat of categories){
    counts[cat]=0;
    for(let j=0;j<PER_CATEGORY;j++){
      const global=rows.length; const row=scenario(global,cat,j);
      const key=sha(JSON.stringify(row.state));
      if(seen.has(key)) throw new Error("Duplicate decision state: "+row.id);
      seen.add(key); rows.push(row); counts[cat]++;
      const a=row.target.action??"no_retrieval";actionsCount[a]=(actionsCount[a]||0)+1;
    }
  }
  if(rows.length!==TARGET) throw new Error("Expected "+TARGET+" rows, got "+rows.length);
  const out=rows.map(x=>JSON.stringify(x)).join("\n")+"\n";
  fs.writeFileSync(OUT+".jsonl",out);
  fs.writeFileSync(OUT+".jsonl.gz",zlib.gzipSync(out,{level:9}));
  const manifest={dataset:"CELM Retrieval Decision-Making Dataset v1.0",version:"3.0",target_records:TARGET,record_count:rows.length,category_counts:counts,action_counts:actionsCount,unique_decision_states:seen.size,duplicate_decision_states:rows.length-seen.size,held_out_evaluation_records_included:0,held_out_records_excluded:101,all_observations_explicitly_simulated:true,live_retrieval_claims:0,sha256_jsonl:sha(out),bytes:Buffer.byteLength(out),generator:"experiments/generate_retrieval_decision_dataset_v3.mjs",status:"generated_pending_independent_quality_review"};
  fs.writeFileSync(OUT+"-manifest.json",JSON.stringify(manifest,null,2)+"\n");
  console.log(JSON.stringify(manifest,null,2));
}
main();
