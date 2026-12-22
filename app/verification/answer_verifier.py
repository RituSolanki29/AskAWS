
import re
from typing import List, Dict

from app.verification.citation_verifier import CitationVerifier
from app.verification.claim_verifier import ClaimVerifier


class AnswerVerifier:

    # Matches standalone citation-label lines such as:
    # *Citation*:, **Citation**:, *Citation:*, Citation:, - *Source*:
    _CITATION_LABEL_ONLY_PATTERN = re.compile(
        r"^(?:[-*•]\s+)?[*_`]*\s*(?:citation|citations|source|sources)"
        r"\s*[*_`]*\s*:\s*[*_`]*\s*$",
        re.IGNORECASE
    )

    # Matches a trailing citation label immediately before a citation token.
    _TRAILING_CITATION_LABEL_PATTERN = re.compile(
        r"(?:\s*[—–\-|])?\s*[*_`]*\s*(?:citation|citations|source|sources)"
        r"\s*[*_`]*\s*:\s*[*_`]*\s*$",
        re.IGNORECASE
    )

    _TABLE_SEPARATOR_CELL_PATTERN = re.compile(r"^:?-{2,}:?$")

    _ATX_HEADING_PATTERN = re.compile(
        r"^\s*#{1,6}\s+(?:\d+[.)]\s*)?(.+?)\s*$"
    )

    _BOLD_HEADING_PATTERN = re.compile(
        r"^\s*\*\*(?:\d+[.)]\s*)?([^*:]+?):?\*\*\s*:?\s*$"
    )

    _PURE_SECTION_LABEL_PATTERN = re.compile(
        r"^(?:possible causes|potential causes|troubleshooting steps|"
        r"recommended solution|problem understanding|references|sources|"
        r"citations?|example|command|note|warning|tip)\s*:?$",
        re.IGNORECASE
    )

    _PARENTHETICAL_FRAGMENT_PATTERN = re.compile(
        r"^\(([^()]+)\)[.!?]*$"
    )

    _TRAILING_PARENTHETICAL_PATTERN = re.compile(
        r"\s*\(([^()]+)\)[.!?]*$"
    )

    _LIST_MARKER_ONLY_PATTERN = re.compile(
        r"^(?:[-*•]+|\(?(?:\d+|[a-zA-Z]{1,2})[.)]?)$"
    )

    def __init__(self):

        print("Initializing combined answer verifier...")

        self.citation_verifier = CitationVerifier()
        self.claim_verifier = ClaimVerifier()

        # Reuse the exact citation regex from CitationVerifier.
        self.citation_pattern = self.citation_verifier.citation_pattern

        print("Combined answer verifier initialized!")

    @staticmethod
    def clean_text(text: str) -> str:

        text = re.sub(r"[*_`]", "", text)
        text = re.sub(r"^\s*[-•]\s+", "", text)
        text = re.sub(r"^\s*(?:\(?\d+[.)]|\(?[a-zA-Z][.)])\s+", "", text)
        text = re.sub(r"\s+", " ", text)

        return text.strip(" \t-*|")

    @classmethod
    def _is_meaningful_claim(cls, text: str) -> bool:
        stripped = text.strip()
        if not stripped or cls._LIST_MARKER_ONLY_PATTERN.match(stripped):
            return False
        words = re.findall(r"[a-zA-Z]{2,}", stripped)
        return len(words) >= 2

    def _strip_citations(self, text: str) -> str:
        return self.citation_pattern.sub(" ", text)

    @classmethod
    def _normalize_section_name(cls, heading: str) -> str:
        lower = re.sub(r"[*_`#]", "", heading).strip().lower()

        if any(k in lower for k in (
            "problem understanding", "problem summary", "overview"
        )):
            return "PROBLEM_UNDERSTANDING"

        if any(k in lower for k in (
            "possible cause", "potential cause", "root cause", "common cause"
        )):
            return "POSSIBLE_CAUSES"

        if any(k in lower for k in (
            "troubleshooting", "diagnostic step", "steps to", "how to"
        )):
            return "TROUBLESHOOTING_STEPS"

        if any(k in lower for k in (
            "recommended solution", "resolution", "next step", "recommendation"
        )):
            return "RECOMMENDED_SOLUTION"

        if any(k in lower for k in (
            "reference", "sources"
        )) or lower == "citations":
            return "REFERENCES"

        return "GENERAL"

    def extract_section(self, answer: str, position: int) -> str:
        """Return the canonical section name enclosing `position`."""

        preceding_text = answer[:position]
        current_section = "GENERAL"
        in_code_block = False

        for raw_line in preceding_text.splitlines():
            line = raw_line.strip()

            if line.startswith("```"):
                in_code_block = not in_code_block
                continue

            if in_code_block or not line:
                continue

            # Never treat standalone citation labels (e.g. **Citation**:) as headings.
            if self._CITATION_LABEL_ONLY_PATTERN.match(line):
                continue

            line_no_cit = self._strip_citations(line).strip()
            if (
                not line_no_cit
                or self._CITATION_LABEL_ONLY_PATTERN.match(line_no_cit)
            ):
                continue

            atx_match = self._ATX_HEADING_PATTERN.match(line)
            if atx_match:
                current_section = self._normalize_section_name(
                    atx_match.group(1)
                )
                continue

            bold_match = self._BOLD_HEADING_PATTERN.match(line)
            if bold_match:
                candidate = bold_match.group(1).strip()
                normalized = self._normalize_section_name(candidate)
                if normalized != "GENERAL":
                    current_section = normalized

        return current_section

    def _extract_from_table_row(self, line: str) -> str:
        raw_cells = [cell.strip() for cell in line.split("|")]
        cells = []

        for cell in raw_cells:
            if not cell:
                continue
            if self._TABLE_SEPARATOR_CELL_PATTERN.match(cell):
                continue

            cell_no_cit = self._strip_citations(cell).strip()
            cell_no_cit = self._TRAILING_CITATION_LABEL_PATTERN.sub(
                "", cell_no_cit
            ).strip()

            if not cell_no_cit:
                continue
            if self._CITATION_LABEL_ONLY_PATTERN.match(cell_no_cit):
                continue
            if re.match(r"^(?:citation|source)s?$", cell_no_cit, re.IGNORECASE):
                continue

            cleaned = self.clean_text(cell_no_cit)
            if cleaned:
                cells.append(cleaned)

        if not cells:
            return ""

        # Skip leading row-index cell (e.g. "| 1 | Cause | Details |").
        if len(cells) >= 2 and re.match(r"^#?\d+$", cells[0]):
            cells = cells[1:]

        if len(cells) == 1:
            return cells[0]

        # Preserve both short label and explanation columns when present.
        combined = cells[0].rstrip(":.,;")
        details = cells[1]
        if details.lower().startswith(combined.lower()):
            return details
        return f"{combined}: {details}"

    @classmethod
    def _is_parenthetical_fragment(cls, text: str) -> bool:
        return bool(cls._PARENTHETICAL_FRAGMENT_PATTERN.match(text.strip()))

    @staticmethod
    def _merge_parenthetical(base_claim: str, parenthetical: str) -> str:
        inner = parenthetical.strip()
        if inner.startswith("(") and inner.endswith((")", ").", ")!", ")?")):
            inner = re.sub(r"^\(|\)[.!?]*$", "", inner).strip()
        if not inner:
            return base_claim
        base = base_claim.rstrip()
        if base.endswith("."):
            return f"{base[:-1]} ({inner})."
        return f"{base} ({inner})"

    def extract_claim(
        self,
        answer: str,
        citation_start: int
    ) -> str:

        preceding_text = answer[:citation_start]

        # If the citation shares a line with earlier text, isolate the segment
        # belonging to this citation (after the previous citation on the same
        # line, unless consecutive citations refer to the same claim).
        line_start = preceding_text.rfind("\n") + 1
        current_line_prefix = preceding_text[line_start:]

        # Skip fenced code blocks and headings/citation-label-only lines.
        if "|" in current_line_prefix:
            table_claim = self._extract_from_table_row(current_line_prefix)
            if table_claim and not self._is_parenthetical_fragment(table_claim):
                return table_claim

        # Handle same-line text before the citation.
        same_line_matches = list(
            self.citation_pattern.finditer(current_line_prefix)
        )
        pending_parenthetical = ""

        if same_line_matches:
            candidate = ""
            # Walk backward across segments between consecutive citations.
            seg_end = len(current_line_prefix)
            for idx in range(len(same_line_matches) - 1, -1, -1):
                seg_start = same_line_matches[idx].end()
                segment = current_line_prefix[seg_start:seg_end]
                segment = self._TRAILING_CITATION_LABEL_PATTERN.sub("", segment)
                seg_clean = self.clean_text(segment).strip(" ,;")
                if (
                    seg_clean
                    and seg_clean.strip(".")
                    and seg_clean.lower() not in {"and", "or"}
                ):
                    if self._is_parenthetical_fragment(seg_clean):
                        if not pending_parenthetical:
                            pending_parenthetical = seg_clean
                    else:
                        candidate = seg_clean
                        break
                seg_end = same_line_matches[idx].start()

            if not candidate:
                before_first = current_line_prefix[:same_line_matches[0].start()]
                before_first = self._TRAILING_CITATION_LABEL_PATTERN.sub(
                    "", before_first
                )
                before_clean = self.clean_text(before_first).strip(" ,;")
                if self._is_parenthetical_fragment(before_clean):
                    if not pending_parenthetical:
                        pending_parenthetical = before_clean
                else:
                    candidate = before_clean
        else:
            stripped_prefix = self._TRAILING_CITATION_LABEL_PATTERN.sub(
                "", current_line_prefix
            ).strip()
            if (
                stripped_prefix
                and not self._CITATION_LABEL_ONLY_PATTERN.match(stripped_prefix)
                and not stripped_prefix.startswith("#")
                and not stripped_prefix.startswith("```")
            ):
                cleaned_prefix = self.clean_text(stripped_prefix)
                if self._is_parenthetical_fragment(cleaned_prefix):
                    pending_parenthetical = cleaned_prefix
                    candidate = ""
                else:
                    # Check if the same line has a sentence followed by a
                    # parenthetical note like "Run cmd. (Requires AWS CLI v2.)"
                    candidate = cleaned_prefix
            else:
                candidate = ""

        if (
            candidate
            and not self._PURE_SECTION_LABEL_PATTERN.match(candidate)
            and self._is_meaningful_claim(candidate)
        ):
            result = candidate.rstrip(":").strip()
            if pending_parenthetical:
                result = self._merge_parenthetical(result, pending_parenthetical)
            return result

        # Otherwise look back over preceding lines (handling standalone
        # `*Citation*:` lines, parenthetical notes, and fenced command blocks).
        prior_text = preceding_text[:line_start]
        lines = prior_text.splitlines()

        in_code_block = False
        code_block_lines = []
        meaningful_lines = []

        for raw_line in lines:
            line = raw_line.strip()

            if line.startswith("```"):
                in_code_block = not in_code_block
                if not in_code_block:
                    code_block_lines = []
                continue

            if in_code_block:
                code_block_lines.append(line)
                continue

            if not line:
                continue

            # Skip standalone citation/source labels including *Citation*:
            # and **Citation**:.
            if self._CITATION_LABEL_ONLY_PATTERN.match(line):
                continue

            # Skip lines containing only a citation (e.g. "*Citation*: [Source: ...]").
            line_without_cit = self._strip_citations(line).strip()
            if (
                not line_without_cit
                or self._CITATION_LABEL_ONLY_PATTERN.match(line_without_cit)
            ):
                continue

            # Ignore Markdown headings and table separator rows.
            if line.startswith("#"):
                continue

            if "|" in line:
                cells = [
                    c.strip() for c in line.split("|") if c.strip()
                ]
                if cells and all(
                    self._TABLE_SEPARATOR_CELL_PATTERN.match(c) for c in cells
                ):
                    continue

            meaningful_lines.append(line)

        if not meaningful_lines:
            return ""

        # Walk backward to find the nearest meaningful non-parenthetical claim.
        for candidate_line in reversed(meaningful_lines):
            if "|" in candidate_line:
                table_claim = self._extract_from_table_row(candidate_line)
                if (
                    table_claim
                    and not self._PURE_SECTION_LABEL_PATTERN.match(table_claim)
                    and not self._is_parenthetical_fragment(table_claim)
                ):
                    if pending_parenthetical:
                        return self._merge_parenthetical(
                            table_claim, pending_parenthetical
                        )
                    return table_claim
                continue

            # Strip any trailing citation label and earlier inline citations.
            cleaned_line = self._strip_citations(candidate_line).strip()
            cleaned_line = self._TRAILING_CITATION_LABEL_PATTERN.sub(
                "", cleaned_line
            ).strip()
            cleaned_line = self.clean_text(cleaned_line)

            if not cleaned_line:
                continue

            if self._PURE_SECTION_LABEL_PATTERN.match(cleaned_line):
                continue

            if self._is_parenthetical_fragment(cleaned_line):
                if not pending_parenthetical:
                    pending_parenthetical = cleaned_line
                continue

            if not self._is_meaningful_claim(cleaned_line):
                continue

            result = cleaned_line.rstrip(":").strip()
            if pending_parenthetical:
                result = self._merge_parenthetical(result, pending_parenthetical)
            return result

        return ""

    _RECOMMENDATION_VERB_PREFIX_PATTERN = re.compile(
        r"^(?:[a-z0-9\s/_-]{2,45}:\s+)?"
        r"(?:(?:first|second|third|next|then|finally|also|to [^,]+|"
        r"if [^,]+)(?:,\s*|\s+))?"
        r"(?:check|verify|confirm|ensure|open|run|execute|use|locate|review|"
        r"select|navigate|inspect|connect|configure|allow|make sure|"
        r"be sure|try|test|start|stop|restart|reboot|add|update|modify|"
        r"enable|disable|install|download|set|specify|reset|retry|"
        r"reconnect|wait|follow|contact|consult|consider|you should|start by)\b",
        re.IGNORECASE
    )

    _RECOMMENDATION_FACT_SPLIT_PATTERN = re.compile(
        r"\s+(?:,?\s*(?:because|since|so\s+that)\s+|,\s*(?:which)\s+|,?\s+as\s+it\s+)",
        re.IGNORECASE
    )

    _RECOMMENDATION_OR_SPLIT_PATTERN = re.compile(
        r",?\s+\bor\s+(?=(?:use|try|run|execute|connect|open|configure)\b)",
        re.IGNORECASE
    )

    _RECOMMENDATION_PURPOSE_FOR_PATTERN = re.compile(
        r"^(?P<action>(?:use|try|enable|configure|connect (?:with|using))\s+"
        r"(?P<subject>(?:AWS\s+Systems\s+Manager\s+)?Session Manager|"
        r"EC2 Instance Connect|AWS CLI(?:\s+version\s+\d+)?|PuTTY|"
        r"Fleet Manager))\s+for\s+(?P<benefit>.+)$",
        re.IGNORECASE
    )

    _RECOMMENDATION_PURPOSE_TO_PATTERN = re.compile(
        r"^(?P<action>(?:use|try|enable|configure|connect (?:with|using))\s+"
        r"(?P<subject>(?:AWS\s+Systems\s+Manager\s+)?Session Manager|"
        r"EC2 Instance Connect|AWS CLI(?:\s+version\s+\d+)?|PuTTY|"
        r"Fleet Manager))\s+to\s+(?P<benefit>(?:push|start|open|connect|"
        r"provide|manage|access|establish|generate|authenticate)\b.+)$",
        re.IGNORECASE
    )

    _COMPOUND_CLAUSE_SPLIT_PATTERN = re.compile(
        r"(?:;\s+|,?\s+and\s+(?:then\s+)?(?=(?:starts?|opens?|pushes?|"
        r"connects?|creates?|sends?|runs?|uses?|allows?|prevents?|"
        r"requires?|provides?|enables?|disables?|checks?|verifies?|"
        r"transfers?|establishes?)\b))",
        re.IGNORECASE
    )

    _LEADING_SUBJECT_VERB_PATTERN = re.compile(
        r"^([A-Z][A-Za-z0-9\s_-]{1,50}?)\s+"
        r"(?:pushes|starts|opens|connects|creates|sends|runs|uses|allows|"
        r"prevents|requires|provides|enables|disables|supports|establishes|"
        r"transfers|is|are|can|may|will)\b"
    )

    _ACTION_SUBJECT_PATTERN = re.compile(
        r"^(?:use|try|run|configure|enable|connect with|connect using)\s+"
        r"((?:AWS\s+Systems\s+Manager\s+)?Session Manager|"
        r"EC2 Instance Connect|AWS CLI(?:\s+version\s+\d+)?|PuTTY|SSH|"
        r"OpenSSH|SCP|Fleet Manager)\b",
        re.IGNORECASE
    )

    _DASH_CLAUSE_SPLIT_PATTERN = re.compile(r"\s+[–—-]\s+")

    _CLAUSE_VERB_PATTERN = re.compile(
        r"\b(?:is|are|was|were|has|have|had|can|could|may|might|must|"
        r"will|would|should|do|does|did|needs?|requires?|allows?|"
        r"provides?|supports?|pushes?|opens?|starts?|connects?|"
        r"prevents?|blocks?|fails?)\b",
        re.IGNORECASE
    )

    def _split_compound_clauses(self, sentence: str) -> List[str]:
        """Split compound factual assertions while keeping noun phrases and
        multi-step imperative lists intact."""

        # Do not split imperative recommendations on 'and then' — those are
        # handled by _split_recommendation_and_fact.
        if self._RECOMMENDATION_VERB_PREFIX_PATTERN.search(sentence.lower()):
            return [sentence]

        # Split dash-separated clauses when both sides are independent clauses
        # (e.g., "Instance has not passed its status checks – an instance may
        # need a few minutes ..."), or strip a non-verbal heading prefix when
        # the right side is a complete clause (e.g., "Lost private key – Amazon
        # EC2 never stores your private key.").
        dash_parts = self._DASH_CLAUSE_SPLIT_PATTERN.split(sentence, maxsplit=1)
        if len(dash_parts) == 2:
            left, right = dash_parts[0].strip(), dash_parts[1].strip()
            left_has_verb = bool(self._CLAUSE_VERB_PATTERN.search(left))
            right_has_verb = bool(self._CLAUSE_VERB_PATTERN.search(right))
            if (
                self._is_meaningful_claim(left)
                and self._is_meaningful_claim(right)
                and left_has_verb
                and right_has_verb
            ):
                left_claims = self._split_compound_clauses(
                    left if left.endswith((".", "!", "?")) else f"{left}."
                )
                right_claims = self._split_compound_clauses(
                    right if right.endswith((".", "!", "?")) else f"{right}."
                )
                return left_claims + right_claims
            if (
                not left_has_verb
                and not self._RECOMMENDATION_VERB_PREFIX_PATTERN.search(left.lower())
                and len(left.split()) <= 8
                and self._is_meaningful_claim(right)
                and (
                    right_has_verb
                    or self._RECOMMENDATION_VERB_PREFIX_PATTERN.search(right.lower())
                )
                and len(right.split()) >= 5
            ):
                right_sentence = (
                    right if right.endswith((".", "!", "?")) else f"{right}."
                )
                return self._split_compound_clauses(right_sentence)

        parts = self._COMPOUND_CLAUSE_SPLIT_PATTERN.split(sentence)
        if len(parts) <= 1:
            return [sentence]

        subject_match = self._LEADING_SUBJECT_VERB_PATTERN.match(parts[0].strip())
        inferred_subject = (
            subject_match.group(1).strip() if subject_match else ""
        )

        clauses: List[str] = []
        for idx, raw_part in enumerate(parts):
            part = raw_part.strip(" ,;")
            if not part:
                continue

            if idx > 0 and inferred_subject and re.match(
                r"^(?:starts?|opens?|pushes?|connects?|creates?|sends?|"
                r"runs?|uses?|allows?|prevents?|requires?|provides?|"
                r"enables?|disables?|checks?|verifies?|transfers?|"
                r"establishes?)\b",
                part,
                re.IGNORECASE,
            ):
                part = f"{inferred_subject} {part}"

            if not part.endswith((".", "!", "?")):
                part = f"{part}."

            if self._is_meaningful_claim(part):
                clauses.append(part)

        return clauses or [sentence]

    def _split_recommendation_and_fact(self, sentence: str) -> List[str]:
        """Separate imperative recommendations from embedded factual
        explanations or capability statements."""

        if not self._RECOMMENDATION_VERB_PREFIX_PATTERN.search(sentence.lower()):
            return [sentence]

        segments = self._RECOMMENDATION_OR_SPLIT_PATTERN.split(sentence)
        results: List[str] = []

        for raw_segment in segments:
            seg = raw_segment.strip(" ,;")
            if not seg:
                continue

            match = self._RECOMMENDATION_FACT_SPLIT_PATTERN.search(seg)
            if match:
                action_part = seg[:match.start()].strip(" ,;")
                connector = match.group(0).strip().lower()
                fact_part = seg[match.end():].strip()

                if (
                    self._is_meaningful_claim(action_part)
                    and self._is_meaningful_claim(fact_part)
                ):
                    if not action_part.endswith((".", "!", "?")):
                        action_part = f"{action_part}."

                    subj_match = self._ACTION_SUBJECT_PATTERN.search(
                        action_part
                    )
                    action_subject = (
                        subj_match.group(1).strip() if subj_match else ""
                    )

                    if "which" in connector and action_subject:
                        fact_part = f"{action_subject} {fact_part}"
                    elif action_subject and re.match(
                        r"^(?:it|this)\s+", fact_part, re.IGNORECASE
                    ):
                        fact_part = re.sub(
                            r"^(?:it|this)\s+",
                            f"{action_subject} ",
                            fact_part,
                            count=1,
                            flags=re.IGNORECASE,
                        )
                    elif "as it" in connector and action_subject:
                        fact_part = f"{action_subject} {fact_part}"

                    if not fact_part.endswith((".", "!", "?")):
                        fact_part = f"{fact_part}."

                    results.extend([action_part, fact_part])
                    continue

            for_match = self._RECOMMENDATION_PURPOSE_FOR_PATTERN.match(seg)
            if for_match:
                action_part = f"{for_match.group('action').strip()}."
                subject = for_match.group("subject").strip()
                benefit = for_match.group("benefit").strip(" .")
                if self._is_meaningful_claim(benefit):
                    results.extend([
                        action_part,
                        f"{subject} provides {benefit}."
                    ])
                    continue

            to_match = self._RECOMMENDATION_PURPOSE_TO_PATTERN.match(seg)
            if to_match:
                action_part = f"{to_match.group('action').strip()}."
                subject = to_match.group("subject").strip()
                benefit = to_match.group("benefit").strip(" .")
                if self._is_meaningful_claim(benefit):
                    results.extend([
                        action_part,
                        f"{subject} can {benefit}."
                    ])
                    continue

            if not seg.endswith((".", "!", "?")):
                seg = f"{seg}."
            results.append(seg)

        return results or [sentence]

    def extract_claims(
        self,
        answer: str,
        citation_start: int
    ) -> List[str]:
        """Extract atomic sentence-level claims associated with a citation."""

        raw_claim = self.extract_claim(answer, citation_start)
        if not raw_claim:
            return []

        # Avoid splitting on list markers (e.g. "a.", "b.", "1.") or "e.g."/"i.e."
        parts = re.split(
            r"(?<!\b[a-zA-Z])(?<!\b\d)(?<!e\.g)(?<!i\.e)(?<=[.!?])\s+",
            raw_claim
        )
        claims: List[str] = []

        for part in parts:
            sentence = self.clean_text(part)
            if not sentence:
                continue

            if self._is_parenthetical_fragment(sentence):
                if claims:
                    claims[-1] = self._merge_parenthetical(
                        claims[-1], sentence
                    )
                continue

            if not self._is_meaningful_claim(sentence):
                continue

            for rec_or_fact in self._split_recommendation_and_fact(sentence):
                for atomic in self._split_compound_clauses(rec_or_fact):
                    claims.append(atomic)

        return claims

    @staticmethod
    def classify_claim(claim: str, section: str = "GENERAL") -> str:

        if section == "REFERENCES":
            return "REFERENCE"

        lower_claim = claim.lower()

        recommendation_patterns = (
            r"^(?:[a-z0-9\s/_-]{2,45}:\s+)?"
            r"(?:(?:first|second|third|next|then|finally|also|to [^,]+|"
            r"(?:if|from|in|on|at|with|when|while|once|after|before|where)\s+[^,]{1,80})"
            r"(?:,\s*|\s+))?"
            r"(?:check|verify|confirm|ensure|open|run|execute|use|locate|review|"
            r"select|navigate|inspect|connect|configure|allow|make sure|"
            r"be sure|try|test|start|stop|restart|reboot|add|update|modify|"
            r"enable|disable|install|download|set|specify|reset|retry|"
            r"reconnect|wait|follow|contact|consult|consider|choose|click|note|"
            r"deploy|build|structure|implement|automate|prepare|keep|minimize|"
            r"embed|adopt|evaluate|place|restore|create|delete|replace|attach|"
            r"detach|retrieve|adjust|repair|fix|look for|you should|start by)\b"
        )

        if re.search(recommendation_patterns, lower_claim):
            return "RECOMMENDATION"

        conditional_possibility_patterns = [
            r"\bif\s+(?:the|a|an|your)\s+[^,]{1,80},\s+",
            r"\bwhen\s+(?:the|a|an|your)\s+[^,]{1,80},\s+",
            r"\b(?:a|an)\s+(?:missing|lost|incorrect|wrong|misconfigured)\b",
        ]

        if any(
            re.search(pattern, lower_claim)
            for pattern in conditional_possibility_patterns
        ):
            return "DOCUMENTED_POSSIBILITY"

        documented_possibility_patterns = [
            r"\bpossible cause\b",
            r"\bpotential cause\b",
            r"\b(?:can|may|might|could)\s+(?:prevent|cause|block|fail|"
            r"indicate|lead to|result in|be missing|be misconfigured|"
            r"be blocked|be using|be outdated|mean|occur)\b",
            r"\b(?:may|might|could)\s+not\s+(?:be|have|allow)\b",
        ]

        explicit_user_state_patterns = [
            r"^your\s+(?:security group|instance|local computer|computer|"
            r"private key|key pair|network|subnet|route table|ip address|"
            r"ssh client|username|user name|permissions)\b",
            r"\byour\s+(?:security group|instance|local computer|computer|"
            r"private key|key pair|network|subnet|route table|ip address|"
            r"ssh client|username|user name|permissions)\s+"
            r"(?:is|are|was|were|has|have|does|doesn't|do|don't|did|"
            r"cannot|can't)\b",
            r"^(?:the\s+)?(?:instance|security group|private key|local computer)\s+"
            r"(?:has not|have not|is|are|was|were|does not|doesn't|did not)\b",
        ]

        user_state_patterns = explicit_user_state_patterns + [
            r"\bthe\s+(?:instance|security group|private key|local computer)\s+"
            r"(?:has not|have not|is|are|was|were|does not|doesn't|did not)\b",
            r"\bdoes not allow\b",
            r"\bdoesn't allow\b",
            r"\bdon't allow\b",
            r"\bisn't allowing\b",
            r"\bnot passed\b",
            r"\bnot yet ready\b",
            r"\bdoes not have\b",
            r"\bdoesn't have\b",
            r"\bcannot connect\b",
            r"\bcan't connect\b",
            r"\bincorrect\b",
            r"\bwrong\b",
            r"\bblocked\b",
            r"\bnot installed\b",
            r"\bmisconfigured\b",
            r"\bnot configured\b",
            r"\bmissing\b",
            r"\blost\b",
        ]

        is_documented_possibility = any(
            re.search(pattern, lower_claim)
            for pattern in documented_possibility_patterns
        )
        is_explicit_user_state = any(
            re.search(pattern, lower_claim)
            for pattern in explicit_user_state_patterns
        )
        is_user_state = any(
            re.search(pattern, lower_claim)
            for pattern in user_state_patterns
        )

        if is_documented_possibility:
            return "DOCUMENTED_POSSIBILITY"

        if section == "POSSIBLE_CAUSES":
            if is_explicit_user_state:
                return "USER_STATE_CLAIM"
            return "DOCUMENTED_POSSIBILITY"

        if is_user_state:
            return "USER_STATE_CLAIM"

        return "DOCUMENTED_FACT"

    _UNSAFE_RECOMMENDATION_PATTERNS = [
        (
            re.compile(r"(?:0\.0\.0\.0/0|::/0|\banywhere\b)", re.IGNORECASE),
            "Recommends opening network access to 0.0.0.0/0 (anywhere) instead "
            "of restricting SSH to your specific IP (/32)."
        ),
        (
            re.compile(r"\bchmod\s+(?:-R\s+)?777\b", re.IGNORECASE),
            "Recommends overly permissive chmod 777 instead of chmod 400/600 "
            "on private key files."
        ),
        (
            re.compile(
                r"\bStrictHostKeyChecking\s*(?:=|\s)\s*no\b",
                re.IGNORECASE
            ),
            "Recommends disabling SSH host key verification."
        ),
    ]

    def verify_recommendation(
        self,
        claim: str,
        evidence: str
    ) -> Dict:
        """Check recommendation safety and alignment with retrieved evidence."""

        for pattern, warning in self._UNSAFE_RECOMMENDATION_PATTERNS:
            if pattern.search(claim):
                return {
                    "status": "UNSAFE_RECOMMENDATION",
                    "recommendation_safe": False,
                    "recommendation_aligned": False,
                    "message": warning,
                }

        claim_tokens = self.claim_verifier.tokenize(claim)
        evidence_sentences = self.claim_verifier.split_sentences(evidence)

        claim_modes = self.claim_verifier.detect_connection_modes(claim)
        best_overlap = 0.0
        mode_mismatch = False

        for sentence in evidence_sentences:
            sent_modes = self.claim_verifier.detect_connection_modes(sentence)
            if claim_modes and sent_modes and claim_modes.isdisjoint(sent_modes):
                mode_mismatch = True
                continue
            sent_tokens = self.claim_verifier.tokenize(sentence)
            if not claim_tokens:
                continue
            overlap = len(claim_tokens & sent_tokens) / len(claim_tokens)
            if overlap > best_overlap:
                best_overlap = overlap

        aligned = best_overlap >= 0.25
        return {
            "status": "NOT_FACT_CHECKED",
            "recommendation_safe": True,
            "recommendation_aligned": aligned,
            "recommendation_overlap": round(best_overlap, 4),
            "message": (
                "Recommendation aligns with retrieved documentation."
                if aligned
                else (
                    "Evidence refers to a different connection mode."
                    if mode_mismatch
                    else "General troubleshooting action; not directly fact-checked."
                )
            ),
        }

    def verify(
        self,
        answer: str,
        retrieved_chunks: List[Dict]
    ) -> Dict:

        # Normalize Unicode dashes and compatibility characters so claim
        # extraction matches CitationVerifier's normalized citation matching.
        answer = self.citation_verifier.normalize_text(answer or "")

        # Step 1: Verify citation references.
        citation_result = self.citation_verifier.verify(
            answer,
            retrieved_chunks
        )

        matches = list(
            self.citation_pattern.finditer(answer)
        )

        claim_results = []
        seen_claims = set()
        duplicates_skipped = 0

        # Step 2: Verify each cited claim while preserving section context.
        for match in matches:

            source = match.group(1).lower()
            page = int(match.group(2))
            section = self.extract_section(answer, match.start())

            if section == "REFERENCES":
                claim_results.append({
                    "claim": f"Reference entry: {source}, Page {page}",
                    "claim_type": "REFERENCE",
                    "section": section,
                    "source": source,
                    "page": page,
                    "status": "NOT_FACT_CHECKED",
                    "confidence": 0.0,
                    "evidence_sentences": [],
                    "message": "Bibliographic reference entry."
                })
                continue

            extracted_claims = self.extract_claims(
                answer,
                match.start()
            )

            if not extracted_claims:
                claim_results.append({
                    "claim": "",
                    "claim_type": "UNEXTRACTED",
                    "section": section,
                    "source": source,
                    "page": page,
                    "status": "NOT_FACT_CHECKED",
                    "confidence": 0.0,
                    "evidence_sentences": [],
                    "message": (
                        "Could not extract preceding claim text for this citation."
                    )
                })
                continue

            # Find evidence matching the citation once per citation.
            matching_chunks = [
                chunk
                for chunk in retrieved_chunks
                if (
                    str(chunk.get("source", "")).lower()
                    == source
                    and int(chunk.get("page", -1))
                    == page
                )
            ]

            evidence = "\n".join(
                chunk.get("text", "")
                for chunk in matching_chunks
            )

            for claim in extracted_claims:
                dedup_key = (
                    re.sub(r"\s+", " ", claim.lower()).strip(" ."),
                    source,
                    page
                )
                if dedup_key in seen_claims:
                    duplicates_skipped += 1
                    continue
                seen_claims.add(dedup_key)

                claim_type = self.classify_claim(claim, section=section)

                if not matching_chunks:
                    claim_results.append({
                        "claim": claim,
                        "claim_type": claim_type,
                        "section": section,
                        "source": source,
                        "page": page,
                        "status": "INVALID_CITATION",
                        "confidence": 0.0,
                        "evidence_sentences": []
                    })
                    continue

                # Recommendations are checked for safety and evidence
                # alignment without being treated as factual assertions.
                if claim_type == "RECOMMENDATION":
                    rec_check = self.verify_recommendation(claim, evidence)
                    claim_results.append({
                        "claim": claim,
                        "claim_type": claim_type,
                        "section": section,
                        "source": source,
                        "page": page,
                        "status": rec_check["status"],
                        "confidence": 0.0,
                        "recommendation_safe": rec_check["recommendation_safe"],
                        "recommendation_aligned": rec_check["recommendation_aligned"],
                        "recommendation_overlap": rec_check.get(
                            "recommendation_overlap", 0.0
                        ),
                        "message": rec_check["message"],
                        "evidence_sentences": []
                    })
                    continue

                # Sentence-level NLI verification with claim-type context.
                result = self.claim_verifier.verify_claim(
                    claim=claim,
                    evidence=evidence,
                    claim_type=claim_type
                )

                result["source"] = source
                result["page"] = page
                result["claim_type"] = claim_type
                result["section"] = section

                claim_results.append(result)

        # Step 3: Calculate verification statistics.
        supported = sum(
            1 for item in claim_results
            if item["status"] == "SUPPORTED"
        )

        contradicted = sum(
            1 for item in claim_results
            if item["status"] == "CONTRADICTED"
        )

        insufficient = sum(
            1 for item in claim_results
            if item["status"] == "INSUFFICIENT_EVIDENCE"
        )

        invalid = sum(
            1 for item in claim_results
            if item["status"] == "INVALID_CITATION"
        )

        not_fact_checked = sum(
            1 for item in claim_results
            if item["status"] == "NOT_FACT_CHECKED"
        )

        documented_facts = sum(
            1 for item in claim_results
            if item["claim_type"] == "DOCUMENTED_FACT"
        )

        documented_possibilities = sum(
            1 for item in claim_results
            if item["claim_type"] == "DOCUMENTED_POSSIBILITY"
        )

        user_state_claims = sum(
            1 for item in claim_results
            if item["claim_type"] == "USER_STATE_CLAIM"
        )

        possible_causes = documented_possibilities + user_state_claims

        unsafe_recommendations = sum(
            1 for item in claim_results
            if item["status"] == "UNSAFE_RECOMMENDATION"
        )

        aligned_recommendations = sum(
            1 for item in claim_results
            if item["claim_type"] == "RECOMMENDATION"
            and item.get("recommendation_aligned", False)
        )

        factual_insufficient = sum(
            1 for item in claim_results
            if item["claim_type"] == "DOCUMENTED_FACT"
            and item["status"] == "INSUFFICIENT_EVIDENCE"
        )

        unextracted = sum(
            1 for item in claim_results
            if item["claim_type"] == "UNEXTRACTED"
        )

        # Step 4: Separate citation validity, contradiction status,
        # recommendation safety, and overall answer quality.
        citation_valid = citation_result["valid"]
        no_contradictions = contradicted == 0

        no_critical_failures = (
            citation_valid
            and len(claim_results) > 0
            and supported > 0
            and no_contradictions
            and invalid == 0
            and unextracted == 0
            and unsafe_recommendations == 0
        )

        if not no_critical_failures:
            answer_quality = "FAIL"
        elif insufficient == 0:
            answer_quality = "PASS"
        else:
            answer_quality = "PASS_WITH_WARNINGS"

        factual_valid = answer_quality == "PASS"
        overall_valid = answer_quality == "PASS"

        return {
            "valid": overall_valid,
            "citation_valid": citation_valid,
            "factual_valid": factual_valid,
            "no_contradictions": no_contradictions,
            "answer_quality": answer_quality,
            "citation_result": citation_result,
            "claim_results": claim_results,
            "total_citations": citation_result["total_citations"],
            "total_claims": len(claim_results),
            "supported": supported,
            "contradicted": contradicted,
            "insufficient": insufficient,
            "factual_insufficient": factual_insufficient,
            "invalid": invalid,
            "not_fact_checked": not_fact_checked,
            "unsafe_recommendations": unsafe_recommendations,
            "aligned_recommendations": aligned_recommendations,
            "documented_facts": documented_facts,
            "documented_possibilities": documented_possibilities,
            "user_state_claims": user_state_claims,
            "possible_causes": possible_causes,
            "unextracted": unextracted,
            "duplicates_skipped": duplicates_skipped
        }

    def print_report(self, result: Dict):

        print(
            "\n========== COMBINED ANSWER VERIFICATION =========="
        )

        print("\nCITATION VERIFICATION:")

        self.citation_verifier.print_report(
            result["citation_result"]
        )

        print("\nCLAIM VERIFICATION:")

        for index, claim in enumerate(
            result["claim_results"],
            start=1
        ):

            print(f"\nClaim {index}: {claim['claim']}")
            print("Section:", claim.get("section", "GENERAL"))
            print("Type:", claim["claim_type"])
            print("Source:", claim["source"])
            print("Page:", claim["page"])
            print("Status:", claim["status"])
            print("Confidence:", claim["confidence"])

            if claim.get("message"):
                print("Message:", claim["message"])

            print("Selected evidence:")

            for item in claim.get(
                "evidence_sentences", []
            ):

                print("  -", item["sentence"])
                print(
                    "    Evidence type:",
                    item.get("evidence_type", "FACTUAL_STATEMENT")
                )
                print(
                    "    Relevance:",
                    item.get("relevance_score", 0.0)
                )
                print(
                    "    Entailment:",
                    round(item["entailment"], 4),
                    f"(eligible: {item.get('eligible_for_support', True)})"
                )
                print(
                    "    Contradiction:",
                    round(item["contradiction"], 4),
                    f"(eligible: {item.get('eligible_for_contradiction', True)})"
                )
                if item.get("suppression_reason"):
                    print(
                        "    Guard:",
                        item["suppression_reason"]
                    )

        print("\n========== VERIFICATION SUMMARY ==========")

        print("Total citations:", result.get("total_citations", 0))
        print("Total claims:", result["total_claims"])
        print("Supported:", result["supported"])
        print("Contradicted:", result["contradicted"])
        print("Insufficient evidence:", result["insufficient"])
        print("Invalid citations:", result["invalid"])
        print("Not fact-checked:", result["not_fact_checked"])
        print("Documented facts:", result.get("documented_facts", 0))
        print("Documented possibilities:", result.get("documented_possibilities", 0))
        print("User-state claims:", result.get("user_state_claims", 0))
        print("Aligned recommendations:", result.get("aligned_recommendations", 0))
        print("Unsafe recommendations:", result.get("unsafe_recommendations", 0))
        print("Unextracted citations:", result.get("unextracted", 0))
        print("Duplicates skipped:", result.get("duplicates_skipped", 0))

        print("\nCitation validity:", result.get("citation_valid", False))
        print("No contradictions:", result.get("no_contradictions", False))
        print("Factual validity:", result.get("factual_valid", False))
        print("Answer quality:", result.get("answer_quality", "FAIL"))
        print("Overall answer status:", result["valid"])

        print("===========================================")
