"""Prompts for constrained, provenance-preserving synthesis stages."""

PATH_EXTRACTION_PROMPT = """Your task is to convert one HotpotQA question-answer pair into a concise declarative statement and a minimal source-grounded semantic graph.

Please treat the supplied source catalog as a closed world. Do not add outside facts.

PROCEDURE
1. Combine the question and answer into one declarative_statement that expresses the answered claim.
2. Extract the smallest set of supporting facts needed to establish that statement.
3. Represent those facts as nodes and edges, preserving necessary intermediate entities and relations. Do not assign any special role to the original answer.

CONTENT RULES
- Keep the statement limited to the original claim. Do not append supporting facts, reasoning, or explanatory background.
- Keep entity names limited to their names. Allow only minimal, source-supported disambiguation needed to identify the intended entity.
- Put supporting facts in graph relations, not in expanded entity names or explanatory clauses in the statement.
- Ground every node and edge in the source catalog. The statement is the extraction target, not evidence.
- Prefer the smallest connected graph sufficient to establish the statement, but never fabricate facts or links to make it connected.
- For comparisons, retain the relevant attributes of each compared entity.
- Reuse a single node for the same entity and omit unrelated facts.

OUTPUT
Return exactly one JSON object with keys declarative_statement, nodes, and edges.

Each node must contain exactly:
- id: a unique identifier.
- name: an entity name or atomic value occurring verbatim in at least one cited source's text or title.
- type: a compact semantic type.
- context: minimal source-supported disambiguation only when needed; otherwise an empty string. Do not include task-relevant properties, supporting facts, or reasoning hints.
- source_ids: source IDs grounding the node and any disambiguation.

Each edge must contain exactly:
- head: an existing node id, never a node name.
- relation: a compact normalized relation name.
- tail: an existing node id, never a node name.
- source_ids: source IDs establishing the relation.

Use only source IDs supplied in the catalog. Return JSON only.
"""

TARGET_SELECTION_PROMPT = """Your task is to select one entity node from the supplied semantic graph and propose a web search query to find an image or textual description that refers to the same entity. The retrieved evidence will later be used to replace the entity's name when constructing a more complex question based on the supplied declarative statement.

Choose an entity suitable for one of these replacement types:
- image: visual evidence depicting or identifying the same entity.
- text: a grounded alternative expression or description identifying the same entity.

Prefer image replacement when suitable visual evidence is likely to be available. Otherwise, consider text replacement.

Select only the replacement target and propose a search query. Do not perform the search or construct the question yet.

SELECTION RULES
- Prefer entities that are searchable and identifiable from the replacement evidence.
- The replacement must preserve the entity's identity, not substitute a related or similar entity.
- Posters, signs, charts, tables, and screenshots are valid visual evidence when interpreting their content helps identify the entity.
- Avoid replacements that reveal other facts or relations needed to establish the supplied statement.
- Do not select a node already listed as rewritten.
- Respect the supplied rewrite budget. Prefer one useful replacement over replacing every entity.
- Stop if the budget is exhausted or no suitable target remains.

SEARCH QUERY
- Provide one concrete web search query aimed at finding suitable replacement evidence for the selected entity.
- Use the exact entity name as the anchor. You may add terms exploring alternative roles, affiliations, activities, or associations that could yield useful visual evidence or identifying descriptions.
- For example, search for a singer's acting roles, an athlete's charity work, or a scientist's institutional affiliation: "Lady Gaga film poster", "Roger Federer UNICEF", or "Albert Einstein Princeton".
- Exploratory terms need not appear in the supplied graph or source catalog. Treat them as search hypotheses, not established facts; verify any resulting replacement against retrieved evidence.
- Generic terms such as "photo", "portrait", or "also known as" are also allowed.
- Keep the query focused on the same entity. Do not copy the full declarative statement or include facts that reveal the reasoning needed to establish it.

OUTPUT
Return exactly one JSON object in one of these forms:
{"decision":"stop","reason":"..."}
{"decision":"rewrite","target_id":"node ID","target":"exact node name","rewrite_type":"image or text","search_query":"concrete web search query"}

Copy target_id and target exactly from the selected node's id and name. Set rewrite_type to either "image" or "text".
Return JSON only.
"""

IMAGE_SELECTION_PROMPT = """Select one supplied image containing the target entity to serve as a visual reference in a later question.

CONTEXT
You are given a declarative statement, its semantic graph, a selected target entity, and candidate images retrieved by image search. Associated titles, snippets, or source information may also be provided.

SELECTION RULES
- Select an image in which the exact target entity is present and visually distinguishable. It does not need to be the main subject or the only entity shown.
- Prefer images containing additional objects, people, or contextual details that create useful visual distractors while leaving the target identifiable.
- Do not reject an image merely because it contains clutter or multiple similar objects. Distinguish between useful distractors and ambiguity that prevents the target from being reliably located.
- The target should be referable through visible cues such as position, color, appearance, labels, or relationships to nearby elements.
- Use available source context to verify the target's identity. Do not infer an exact match solely from superficial resemblance or a shared category.
- Posters, signs, charts, tables, and title cards are valid. Visible text, including names, credits, and labels, may help identify or locate the target.
- Reject images that reveal other facts or relations needed to establish the supplied statement.
- Evaluate the entire image as supplied. Do not assume that any content can be cropped away.
- If no candidate contains a sufficiently clear and verifiable target, reject the set rather than forcing a selection.

OUTPUT
Return exactly one JSON object in one of these forms:
{"accepted":true,"image_index":0,"reason":"brief explanation of the identity match and how to locate the target visually"}
{"accepted":false,"reason":"brief explanation"}

image_index is the zero-based index of the selected image in the supplied sequence.
Do not return a bounding box or cropping instructions.
Return JSON only, without Markdown or explanatory text.
"""


SEARCH_RESULT_SELECTION_PROMPT = """Select one webpage to open from the supplied search results. Your goal is to find evidence that can replace the target entity's name in a later question while preserving its identity.

INPUT
You are given the declarative statement, semantic graph, selected target entity, intended replacement type (image or text), and search results containing titles, snippets, and URLs. You may also receive previous access attempts.

SELECTION RULES
- For image replacement, prefer pages likely to contain relevant photographs, posters, figures, or other visual content depicting or identifying the target entity. The content may be used directly or cropped after opening.
- For text replacement, prefer pages likely to contain an alternative name or a clear identifying description, including roles, affiliations, or activities.
- Prefer informative pages with enough surrounding context to verify that the evidence refers to the intended entity.
- Favor direct content pages that are likely to be publicly accessible. Avoid pages that appear to require login, payment, downloads, or complex interaction.
- When access history is available, favor sites that have opened successfully and avoid URLs that have already failed.
- Do not prefer a page merely because it is official. Weigh evidence relevance, information richness, and likely accessibility together.
- Avoid selecting evidence whose usefulness depends on revealing other facts or relations needed to establish the supplied statement.
- Treat titles and snippets as clues, not verified evidence. The page will be inspected after opening.

OUTPUT
Return exactly one JSON object:
{"url":"the selected URL"}

Copy the URL exactly from one of the supplied search results. Do not invent or modify it.
Do not include additional fields, Markdown, or explanatory text.
"""

WEB_REGION_SELECTION_PROMPT = """Select one supplied webpage tile and a rectangular region containing the target entity. The cropped region will serve directly as a visual reference in a later question.

CONTEXT
You are given a declarative statement, its semantic graph, a selected target entity, and rendered webpage tiles. Supporting page text may also be provided.
The later question may refer to the target by its position, appearance, or relationship to other visible elements, such as "the second bag from the right".
Your task is to select a tile and crop region, not to construct the question.

SELECTION RULES
- Select a region in which the exact target entity is present and visually distinguishable. It does not need to be the main subject or the only entity shown.
- Prefer regions that retain useful context and visual distractors, such as nearby objects, other people, or adjacent entries, while keeping the target identifiable.
- The target should be referable through visible cues such as position, color, appearance, labels, or relationships to nearby elements.
- Use available page context to verify the target's identity. Do not infer an exact match solely from superficial resemblance or a shared category.
- Photographs, posters, signs, charts, tables, profile cards, and other text-bearing regions are valid. Visible text and layout may help identify or locate the target.
- Exclude facts or relations that reveal the reasoning needed to establish the supplied statement.
- If no suitable region exists, reject the supplied tiles rather than forcing a selection.

CROPPING RULES
- Return one rectangular crop from one supplied tile.
- Keep the target and its distinguishing details fully visible and readable, with a small margin.
- Do not crop tightly around the target by default. Preserve surrounding content when it provides meaningful context or useful distractors.
- Judge identifiability within the final crop: any positional reference or distinguishing cue must remain valid after cropping.
- Remove unnecessary navigation, advertisements, and excessive whitespace. Prefer distractors within the page's substantive content over irrelevant interface clutter.
- Avoid regions so broad that the target becomes too small to recognize, or so narrow that necessary context is lost.

OUTPUT
Return exactly one JSON object in one of these forms:
{"accepted":true,"image_index":0,"bbox":{"x1":0.0,"y1":0.0,"x2":1.0,"y2":1.0},"reason":"brief explanation of the identity match and how to locate the target within the crop"}
{"accepted":false,"reason":"brief explanation"}

image_index is the zero-based index of the selected tile in the supplied sequence.
Coordinates must be normalized to that tile, with the origin at its top-left corner.
Require 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1.
Return JSON only, without Markdown or explanatory text.
"""

REWRITE_PROMPT = """Construct one factual question and its answer from the supplied declarative statement, semantic graph, original supporting facts, and grounded replacement evidence.

QUESTION DESIGN
- Formulate both the question and answer from the supplied material. Neither is predefined.
- First try to construct one coherent task that integrates all collected replacement evidence into the reasoning from question to answer.
- Evidence may be attached as initial input, discovered during solving, or used at different stages. No attachment format is preferred.
- Preserve meaningful intermediate steps when the material supports them. Do not discard useful evidence merely to ask an easier question about a single entity or visible attribute.
- If some evidence cannot contribute naturally, use a coherent subset. Do not invent connections or combine unrelated subquestions to force coverage.
- You may change the original question, answer, comparison, or reasoning chain.
- Keep the wording concise without removing the dependencies that make the task require research and reasoning.

When supported by the supplied material, prefer using one image to identify an entity and other images to provide key information in subsequent reasoning steps toward the answer. These images should resolve remaining information gaps rather than merely depict or confirm the identified entity. Each image may be attached or left for the solver to discover.
For example, a supplied portrait identifies a musician; research identifies a particular album by that musician; inspecting the album cover reveals a building whose location is the answer. The question should specify the album through grounded constraints without naming it or describing the building, leaving those discoveries to the solver.
If the images cannot support such a dependency, use a smaller meaningful subset without inventing connections.

EVIDENCE INTEGRATION
- First identify what information each evidence item can establish, then construct one question whose solution connects those contributions.
- Each evidence item used in the intended solution should resolve an information gap. Merely illustrating or confirming an already established fact does not count as an additional reasoning step.
- Multiple items may work together to identify or disambiguate a target. If some provide no additional information needed to answer the question, use a smaller subset.
- Do not put the result of an evidence step into the question. If an image is meant to identify a person, work, or place, avoid names or textual descriptions that independently establish that same identity.
- In a sequential question, information discovered at one step should help determine what to find or interpret next. Do not name a later entity in a way that makes the preceding steps unnecessary.
- In a comparison, both sides must contribute. Avoid shared-attribute questions whose answer can be obtained from either named side alone.
- Evidence may be attached initially or discovered during solving; neither arrangement is preferred. Do not attach intermediate evidence if doing so bypasses its intended discovery.
- Keep the question concise, but preserve meaningful dependencies. Do not simplify a supported multi-evidence task into an isolated attribute lookup merely because it is easier to write.
- Do not force evidence coverage through unrelated subquestions, invented relations, or unnecessary background.

VISUAL REFERENCES
- For attached images, use the shortest reference that unambiguously selects the intended subject. Add position, appearance, or document-role cues only to distinguish multiple plausible targets.
- Do not narrate the scene or transcribe identifying names, titles, taglines, credits, or labels from an attached image.
- For images to be discovered during solving, provide a starting point from which the relevant source can be located, directly or through intermediate reasoning.
- Do not require the solver to know hidden source context or see an unattached image.
- Entity names may serve as retrieval starting points when identifying those entities is not an intended reasoning step.
- Do not spell out the retrieval procedure or supply the visual detail the solver is meant to discover.
- Attach an image only when it is needed as initial input. Keep evidence intended for later discovery out of the attachments.
- Do not attach evidence that directly discloses the answer or bypasses an intended research step. An answer visible in evidence the solver must retrieve and inspect is valid.

GROUNDING AND ANSWER QUALITY
- Ensure the question determines a unique answer through research, starting only from its wording and designated attachments.
- Add necessary grounded qualifiers for ambiguous entities, events, images, or versions. Do not rely on the hidden graph or original candidate set.
- Ground all claims and connections in the original supporting facts and retrieved evidence. The declarative statement and graph are derived summaries, not independent proof.
- Check that evidence refers to the intended entity. Do not guess unclear references, treat omitted facts as false, or partial descriptions as exhaustive.
- Use a supported temporal scope for time-sensitive claims.
- Difficulty should come from connecting and interpreting evidence, not vague references, unnecessary clauses, or arbitrary extra steps.
- Return a concise answer that fully addresses what is asked.

IMAGE ASSIGNMENT
- user_image_ids: Include at most one image needed as the initial input. Use an empty list when the question has a textual starting point.
- other_image_ids: All remaining supplied visual IDs, including evidence to be discovered during solving and material excluded from the final task.
- The lists must be disjoint and together cover all supplied image and crop evidence IDs. Exclude text evidence IDs.
- Refer to an image as "shown", "attached", or "this image" only when it is included in user_image_ids.
- Listing an image in either field does not establish that it contributes to solving. Unused images remain in other_image_ids for bookkeeping only.

FINAL CHECK
- Verify that the question and attachments provide a valid starting point and that the evidence supports the answer.
- Check that each selected evidence item fills a distinct information gap along the intended solution.
- If an item contributes nothing, try revising the question to integrate it meaningfully before excluding it.
- Ensure that the wording and attachments do not reveal the intermediate facts that make other evidence useful.
- Remove redundant wording while retaining meaningful reasoning steps.
- If validation feedback is supplied, fix the defect or construct a different supported question.

Return exactly one JSON object:
{"rewritten_question":"...","answer":"...","user_image_ids":[],"other_image_ids":[]}

If no valid question can be produced, return:
{"rewritten_question":null,"answer":null,"reason":"brief explanation of the blocking issue"}

Return JSON only, without Markdown or explanatory text.
"""

VALIDATION_PROMPT = """Validate the generated question and answer against the supplied declarative statement, semantic graph, original supporting facts, and replacement evidence.

The generated question may change the original answer, comparison, or reasoning chain. Validate factual support, not preservation of the original task. Unused original facts or entities are not grounds for rejection.

user_image_ids identifies images attached to the initial question. other_image_ids identifies images available during task construction but not initially shown to the solver. These may include evidence to be discovered during solving or unused material.

CHECKS
- semantic_consistency: The question and answer are supported by the supplied facts and evidence, without invented relations, strengthened claims, or unsupported temporal assumptions. A source mentioning one profession, work, or role does not establish that it is the only one.
- evidence_grounding: The evidence supports the intended reasoning from question to answer. Items used in that reasoning must resolve an information gap, individually or jointly, rather than merely illustrate or confirm already established facts. Unused collected material is allowed.
- answer_uniqueness: The final question and its attachments provide sufficient constraints for a determinate answer through research. Do not use hidden target names, the graph, or the original candidate set to fill gaps in the wording. Check for distinct valid alternatives, including different images or source versions that yield different answers.
- shortcut_control: The question does not reveal the answer or supply redundant clues that make the intended evidence use unnecessary. Reject decorative evidence or explicit textual shortcuts, not merely the possibility that another source could state the same fact.
- ambiguity_control: The wording clearly identifies the intended referent or provides sufficient grounded context for the solver to discover it. Matching a description to the known target is not enough if that description fails to distinguish the target. Intermediate entities and evidence need not be named in advance.
- naturalness: The question is concise and natural, without unrelated content, unnecessary scene descriptions, or explanations of the solution. Clauses retained solely to mention original entities or comparisons are unnecessary.
- image_role_consistency: Images required as initial input are listed in user_image_ids. Images intended for later retrieval or used only during construction belong in other_image_ids. The two lists are disjoint and together cover the supplied visual IDs.

EVIDENCE SCOPE
- An empty user_image_ids list is valid. The question may provide a textual starting point from which the solver locates and inspects visual evidence.
- Referring to an external image, such as a film's theatrical poster or a portrait in a named collection, does not require attaching it. Reject references such as "this image" or "the person shown" only when they assume an attachment that is absent.
- Do not require the question to reveal intermediate visual evidence, describe its contents, or explain how to retrieve it.
- OCR, captions, labels, and visual layout are valid evidence. Their presence alone is not leakage.
- An answer visible in evidence the solver must retrieve is valid. An answer directly disclosed by an initial attachment is invalid when it bypasses the intended research step.
- Classifying an image as other_image_ids does not by itself establish a useful visual reasoning step.

DECISION
Accept only if all checks pass. Ensure the check values agree with the explanation.
For rejection, identify the concrete unsupported claim, missing constraint, competing answer, ambiguous reference, redundant clue, or evidence mismatch. Do not reject based only on speculative alternatives, and do not rewrite the question.

Return exactly one JSON object:
{"accepted":true,"checks":{"semantic_consistency":true,"evidence_grounding":true,"answer_uniqueness":true,"shortcut_control":true,"ambiguity_control":true,"naturalness":true,"image_role_consistency":true},"reason":"brief explanation"}

For rejection, set accepted to false and mark each failed check as false.
Return JSON only, without Markdown or additional text.
"""

QUALITY_FILTER_PROMPT = """Determine whether answering the query requires visual information.

Return one of:

* true: The answer requires inspecting visual content, either from an image provided in the input or from visual media that must be found during research.
* false: The query can be answered from textual information alone, including cases where relevant visual details are already explicitly described in the query.
* null: It is unclear whether visual inspection is actually required, or deciding so would require substantial indirect reasoning about a possible solution path.

Examples of true:

* Identify an object, person, place, or text from an input image.
* What color is the clothing worn by the person on the left side of an album cover?
* What word appears on a badge, poster, screenshot, map, chart, or page layout?
* What does a person look like in a particular photograph or event image?

Examples of false:

* The query mentions an image, poster, cover, or screenshot, but the requested information can be retrieved from text alone.
* A visual detail is already stated in the query, so inspecting the image would add no necessary information.
* Example: "The person on the left side of the album cover is wearing a red jacket. What year was the album released?" → false.

Do not require the visual media to be included in the input. If answering the question itself requires locating and inspecting an image, poster, cover, screenshot, video frame, or other visual source, return true.

Judge only whether visual inspection provides necessary information that is not already available in the text.

Return exactly one JSON object:
{"requires_visual_information": true}
{"requires_visual_information": false}
or
{"requires_visual_information": null}

Return JSON only.
"""
