
import re
import unicodedata
from typing import List, Dict


class ClaimVerifier:

    _PDF_HEADER_PATTERN = re.compile(
        r"\bAmazon Elastic Compute Cloud User Guide\b\s*",
        re.IGNORECASE
    )

    _LEAD_IN_PATTERN = re.compile(
        r"^(?:(?:first|second|third|next|then|finally|also|additionally|"
        r"alternatively|note|tip|important|please|remember to|"
        r"don't forget to|do not forget to)\s*(?:[:,]\s*|\s+)"
        r"|(?:if|when|while|before|after|once|unless|to|in order to|"
        r"in the|on the|from the|for)\s+[^,]{1,100},\s+"
        r"|[^:.]{1,40}:\s+)",
        re.IGNORECASE
    )

    _STRONG_IMPERATIVE_PATTERN = re.compile(
        r"^(?:check|verify|confirm|ensure|make sure|be sure|review|inspect|"
        r"locate|navigate|double[-\s]?check|refer to|consult|troubleshoot|"
        r"follow|contact|sign in|log in|turn on|turn off|authorize)\b",
        re.IGNORECASE
    )

    _ACTION_IMPERATIVE_PATTERN = re.compile(
        r"^(?:open|run|use|select|connect|configure|allow|add|update|modify|"
        r"enable|disable|start|stop|restart|reboot|try|test|see|install|"
        r"download|specify|set|choose|determine|validate|create|delete|"
        r"replace|attach|detach|associate|disassociate|assign|grant|revoke|"
        r"copy|paste|save|change|edit|reset|remove|retry|reconnect|ping|"
        r"trace|monitor|examine|adjust|increase|decrease|switch|launch)\s+"
        r"(?:the|a|an|your|this|these|those|that|whether|if|to|for|in|on|"
        r"with|from|into|by|using|it|all|any|inbound|incoming|outbound|"
        r"port|ssh|tcp|udp|ip|ec2|aws|sudo|chmod|-)\b",
        re.IGNORECASE
    )

    _USER_DIRECTIVE_PATTERN = re.compile(
        r"^(?:you\s+(?:should|need to|might want to|can)\s+"
        r"(?:check|verify|confirm|ensure|make sure|review|inspect|open|run|"
        r"use|locate|select|navigate|configure|install|download|modify|"
        r"update|add|enable|disable|try|test|see|refer to|contact)\b"
        r"|for more information\s*,\s*see\b)",
        re.IGNORECASE
    )

    _NOUN_SUBJECT_GUARD_PATTERN = re.compile(
        r"^(?:check|review|test|start|stop|update|change|open|select|run|"
        r"connect)\s+"
        r"(?!(?:that|whether|if|the|your|a|an|this|these|those)\b)"
        r"\w+(?:\s+\w+)?\s+"
        r"(?:is|are|was|were|has|have|had|can|could|may|might|must|will|"
        r"would|should|do|does|did|allow|allows|fail|fails|take|takes|"
        r"support|supports|show|shows|indicate|indicates|occur|occurs)\b",
        re.IGNORECASE
    )

    _HEDGED_PATTERN = re.compile(
        r"\b(?:might|may|could|possibly|perhaps|probably|potentially|"
        r"sometimes|occasionally|presumably|apparently|arguably|"
        r"most likely|likely|unlikely|usually|typically|generally|often|"
        r"normally|it is possible|there can(?: still)? be|in some cases|"
        r"depending on|not necessarily|can sometimes|can vary|"
        r"is likely to|is unlikely to|may or may not)\b",
        re.IGNORECASE
    )

    _NORMATIVE_PATTERN = re.compile(
        r"\b(?:must|should|need to|needs to|needs an?|need an?|"
        r"required to|is required|are required|has to|have to|ought to)\b",
        re.IGNORECASE
    )

    _OPTION_OR_CAPABILITY_PATTERN = re.compile(
        r"\b(?:you can|as an alternative)\b",
        re.IGNORECASE
    )

    # An imperative sentence with a factual explanation.
    # Example: "Make sure you're using AWS CLI version 2 because
    # the SSH command is only available in this major version."
    _MIXED_FACT_PATTERN = re.compile(
        r"\b(?:"
        r"because|since|as|"
        r"which means|this means|which is why|therefore|"
        r"only available|only works|available only|"
        r"is required|are required|requires|must be|cannot be|"
        r"does not support|do not support|not supported|"
        r"available in|supported in|introduced in|deprecated in|"
        r"version\s+\d+|v\d+"
        r")\b",
        re.IGNORECASE
    )

    _TECHNICAL_PHRASES = (
        "port 22",
        "tcp 22",
        "tcp port 22",
        "private key",
        "public key",
        "key pair",
        "status checks",
        "status check",
        "security group",
        "network acl",
        "ssh client",
        "aws cli",
        "version 2",
        "cli v2",
        "cli version 2",
        "session manager",
        "instance connect",
        "ec2 instance connect",
        "internet gateway",
        "route table",
        "elastic ip",
        "browser based",
        "user name",
        "inbound ssh",
        "incoming ssh",
        "instance id",
        "few minutes",
        "accept connection requests",
        "chmod 400",
        "browser based shell",
        "alternative to key pairs",
        "key permissions",
        "bastion host",
        "private subnet",
        "public dns",
        "public ip",
        "instance connect endpoint",
    )

    _VERSION_CONSTRAINT_PATTERN = re.compile(
        r"\b(?:version\s+\d+|v\d+|major\s+version)\b",
        re.IGNORECASE
    )

    _CONNECTION_MODE_PATTERNS = {
        "session_manager": re.compile(r"\bsession\s+manager\b", re.IGNORECASE),
        "eic_endpoint": re.compile(
            r"\bec2\s+instance\s+connect\s+endpoint\b",
            re.IGNORECASE
        ),
        "ec2_instance_connect": re.compile(
            r"\bec2\s+instance\s+connect(?!\s+endpoint)\b",
            re.IGNORECASE
        ),
        "eic_ssh": re.compile(
            r"\bec2-instance-connect\s+ssh\b",
            re.IGNORECASE
        ),
        "putty": re.compile(r"\bputty\b", re.IGNORECASE),
        "fleet_manager": re.compile(r"\bfleet\s+manager\b", re.IGNORECASE),
        "rdp": re.compile(r"\brdp\b", re.IGNORECASE),
    }

    def __init__(
        self,
        entailment_threshold: float = 0.70,
        contradiction_threshold: float = 0.70,
        max_evidence_sentences: int = 3,
        min_relevance_for_evidence: float = 0.18,
        min_relevance_for_support: float = 0.35,
        min_relevance_for_contradiction: float = 0.40,
        max_relevance_gap_for_contradiction: float = 0.25,
        high_relevance_entailment_threshold: float = 0.60,
        high_relevance_threshold: float = 0.55,
        high_entailment_threshold: float = 0.75,
        minimum_relevance_for_high_entailment: float = 0.20
    ):
        print("Initializing claim verifier (NLI model deferred)...")

        self.model = None
        self.label_mapping = None



        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        self.max_evidence_sentences = max_evidence_sentences
        self.min_relevance_for_evidence = min_relevance_for_evidence
        self.min_relevance_for_support = min_relevance_for_support
        self.min_relevance_for_contradiction = min_relevance_for_contradiction

        self.high_relevance_entailment_threshold = (
            high_relevance_entailment_threshold
        )

        self.high_relevance_threshold = high_relevance_threshold
        self.high_entailment_threshold = high_entailment_threshold

        self.minimum_relevance_for_high_entailment = (
            minimum_relevance_for_high_entailment
        )

        print("Claim verifier initialized. NLI model will load on demand.")

    def _load_model(self):

        if self.model is not None:
            return

        print("Loading NLI claim verification model...")

        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(
            "cross-encoder/nli-deberta-v3-small",
            device="cpu"
        )

        self.label_mapping = self.model.model.config.id2label

        print("NLI model loaded successfully!")
        print("Model labels:", self.label_mapping)


    @staticmethod
    def normalize_text(text: str) -> str:
        return unicodedata.normalize("NFKC", text)

    @classmethod
    def is_imperative_sentence(cls, text: str) -> bool:

        cleaned = cls.normalize_text(text)
        cleaned = re.sub(
            r"^\s*(?:[-*•]|\d+[.)])\s*",
            "",
            cleaned
        ).strip()

        cleaned = cleaned.strip("\"'`*_ ")

        if not cleaned:
            return False

        for _ in range(2):
            updated = cls._LEAD_IN_PATTERN.sub(
                "",
                cleaned,
                count=1
            ).strip()

            if updated == cleaned:
                break

            cleaned = updated

        if cls._USER_DIRECTIVE_PATTERN.search(cleaned):
            return True

        if cls._NOUN_SUBJECT_GUARD_PATTERN.search(cleaned):
            return False

        if cls._STRONG_IMPERATIVE_PATTERN.search(cleaned):
            return True

        if cls._ACTION_IMPERATIVE_PATTERN.search(cleaned):
            return True

        return False

    @classmethod
    def is_hedged_sentence(cls, text: str) -> bool:
        return bool(
            cls._HEDGED_PATTERN.search(cls.normalize_text(text))
        )

    @classmethod
    def is_normative_sentence(cls, text: str) -> bool:
        return bool(
            cls._NORMATIVE_PATTERN.search(cls.normalize_text(text))
        )

    @classmethod
    def is_option_or_capability_sentence(cls, text: str) -> bool:
        return bool(
            cls._OPTION_OR_CAPABILITY_PATTERN.search(
                cls.normalize_text(text)
            )
        )

    @classmethod
    def _normalize_imperative_to_requirement(cls, sentence: str) -> str:
        """Convert an imperative instruction like 'Ensure that X' or 'Allow X'
        into a declarative requirement statement for NLI entailment evaluation."""

        normalized = cls.normalize_text(sentence).strip()
        allow_match = re.match(
            r"^allow\s+(.+)$",
            normalized,
            flags=re.IGNORECASE,
        )
        if allow_match:
            body = allow_match.group(1).strip().rstrip(".")
            return f"{body[0].upper()}{body[1:]} must be allowed."

        stripped = re.sub(
            r"^(?:check|verify|confirm|ensure|make sure|be sure)\s+"
            r"(?:that\s+|whether\s+)?",
            "",
            normalized,
            count=1,
            flags=re.IGNORECASE,
        ).strip()

        if stripped and stripped != normalized:
            return f"Requirement: {stripped[0].upper()}{stripped[1:]}"
        return f"It is required to {normalized[0].lower()}{normalized[1:]}"

    @classmethod
    def _normalize_capability_sentence(cls, sentence: str) -> str:
        """Strip leading 'As an alternative to ..., you can' framing to help
        NLI match capability claims."""

        normalized = cls.normalize_text(sentence).strip()
        alt_match = re.match(
            r"^as an alternative to\s+([^,]+),\s+you can use\s+(.+)$",
            normalized,
            flags=re.IGNORECASE,
        )
        if alt_match:
            alt_target = alt_match.group(1).strip()
            rest = alt_match.group(2).strip()
            return f"As an alternative to {alt_target}, {rest}"
        return re.sub(
            r"^(?:you can|as an alternative,?\s+you can)\s+",
            "",
            normalized,
            count=1,
            flags=re.IGNORECASE,
        ).strip()

    @classmethod
    def detect_connection_modes(cls, text: str) -> set:
        normalized = cls.normalize_text(text)
        return {
            mode
            for mode, pattern in cls._CONNECTION_MODE_PATTERNS.items()
            if pattern.search(normalized)
        }

    @classmethod
    def classify_evidence_sentence(cls, sentence: str) -> str:

        # Check mixed sentences before classifying pure instructions.
        if (
            cls.is_imperative_sentence(sentence)
            and cls._MIXED_FACT_PATTERN.search(sentence)
        ):
            return "MIXED_INSTRUCTION_AND_FACT"

        if cls.is_imperative_sentence(sentence):
            return "IMPERATIVE_INSTRUCTION"

        if cls.is_hedged_sentence(sentence):
            return "HEDGED_POSSIBILITY"

        if cls.is_normative_sentence(sentence):
            return "NORMATIVE_REQUIREMENT"

        if cls.is_option_or_capability_sentence(sentence):
            return "OPTION_OR_CAPABILITY"

        return "FACTUAL_STATEMENT"

    @classmethod
    def clean_claim(cls, claim: str) -> str:

        claim = cls.normalize_text(claim)
        claim = re.sub(r"[*_`]", "", claim)

        claim = re.sub(
            r"\[(?:Source:\s*)?[^\]]+Page:\s*\d+\]",
            "",
            claim,
            flags=re.IGNORECASE
        )

        claim = re.sub(
            r"【(?:Source:\s*)?[^】]+Page:\s*\d+】",
            "",
            claim,
            flags=re.IGNORECASE
        )

        return re.sub(r"\s+", " ", claim).strip()

    @classmethod
    def split_sentences(cls, text: str) -> List[str]:

        if not text or not text.strip():
            return []

        text = cls.normalize_text(text)

        blocks = re.split(
            r"\n\s*\n|\n(?=\s*(?:[-*•]|\d+[.)])\s+)|\s+•\s+",
            text
        )

        sentences = []

        for block in blocks:

            normalized_block = cls._PDF_HEADER_PATTERN.sub(
                " ",
                block
            )

            normalized_block = re.sub(
                r"\s+",
                " ",
                normalized_block
            ).strip()

            if not normalized_block:
                continue

            # Split duplicated PDF headings.
            normalized_block = re.sub(
                r"\b([A-Z][\w-]*(?:\s+[A-Z][\w-]*){0,2})\s+"
                r"(?=\1\s+(?:is|are|was|were|provides|allows|supports|"
                r"uses|can|helps|lets|enables)\b)",
                r"\1. ",
                normalized_block
            )

            # Split headings followed by imperative instructions.
            normalized_block = re.sub(
                r"(?<=[a-z0-9)])\s+"
                r"(?=(?:Ensure|Verify|Confirm|Check|Make sure|Be sure)\s+"
                r"(?:that|whether|if|the|your|a|an|inbound|incoming)\b)",
                ". ",
                normalized_block
            )

            # Split headings followed by conditional clauses.
            normalized_block = re.sub(
                r"(?<=[a-z0-9)])\s+"
                r"(?=If\s+(?:you|your|their|the|an|a)\b)",
                ". ",
                normalized_block
            )

            parts = re.split(
                r"(?<=[.!?])\s+",
                normalized_block
            )

            for part in parts:

                part = part.strip(" •")

                if part:
                    sentences.append(part)

        return sentences

    _TOKEN_CANONICAL_MAP = {
        "connections": "connect",
        "connection": "connect",
        "connecting": "connect",
        "requests": "request",
        "instances": "instance",
        "checks": "check",
        "groups": "group",
        "rules": "rule",
        "keys": "key",
        "clients": "client",
        "commands": "command",
        "permissions": "permission",
        "incoming": "inbound",
        "store": "keep",
        "stores": "keep",
        "storing": "keep",
        "keeps": "keep",
        "lose": "lost",
        "losing": "lost",
    }

    @classmethod
    def tokenize(cls, text: str) -> set:

        # Preserve negation words ("not", "no", "never") so affirmative and
        # negated claims are not treated as identical during evidence selection.
        stop_words = {
            "a", "an", "the", "is", "are", "was", "were",
            "be", "been", "being", "to", "of", "in", "on",
            "for", "and", "or", "but", "with", "by", "from",
            "as", "at", "it", "this", "that", "these", "those",
            "can", "could", "should", "would", "will", "may",
            "might", "must", "do", "does", "did",
            "if", "then", "than", "you", "your", "we", "they",
            "their", "there", "here", "how", "what", "when",
            "where", "which", "who", "has", "have", "had"
        }

        normalized = cls.normalize_text(text).lower()

        # Make common AWS version and hyphenated expressions comparable.
        normalized = re.sub(
            r"\bv(\d+)\b",
            r"version \1",
            normalized
        )
        normalized = re.sub(r"[\u2010-\u2014\u2212\-/]+", " ", normalized)

        raw_tokens = re.findall(r"[a-z0-9]+", normalized)
        tokens = {
            cls._TOKEN_CANONICAL_MAP.get(tok, tok)
            for tok in raw_tokens
            if tok not in stop_words
        }

        return tokens - stop_words

    @classmethod
    def extract_technical_phrases(cls, text: str) -> set:

        normalized = cls.normalize_text(text).lower()
        normalized = re.sub(r"\bv(\d+)\b", r"version \1", normalized)
        normalized = re.sub(r"[\u2010-\u2014\u2212\-/]+", " ", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()

        return {
            phrase
            for phrase in cls._TECHNICAL_PHRASES
            if re.search(rf"\b{re.escape(phrase)}\b", normalized)
        }

    def rank_evidence_sentences(
        self,
        claim: str,
        evidence: str
    ) -> List[Dict]:

        sentences = self.split_sentences(evidence)
        claim_tokens = self.tokenize(claim)
        claim_phrases = self.extract_technical_phrases(claim)

        if not sentences or not claim_tokens:
            return []

        ranked_sentences = []
        seen_sentences = set()

        for sentence in sentences:

            dedup_key = re.sub(
                r"\s+", " ", self.normalize_text(sentence).lower()
            ).strip()
            if dedup_key in seen_sentences:
                continue
            seen_sentences.add(dedup_key)

            sentence_tokens = self.tokenize(sentence)
            sentence_phrases = self.extract_technical_phrases(sentence)

            common_tokens = claim_tokens.intersection(sentence_tokens)
            common_phrases = claim_phrases.intersection(sentence_phrases)

            shared_count = len(common_tokens)
            phrase_matches = len(common_phrases)

            if shared_count < 2 and phrase_matches == 0:
                continue

            effective_shared = shared_count + phrase_matches
            effective_claim_total = len(claim_tokens) + len(claim_phrases)
            effective_sentence_total = (
                len(sentence_tokens) + len(sentence_phrases)
            )

            recall_score = (
                effective_shared / max(effective_claim_total, 1)
            )

            precision_score = (
                effective_shared / max(effective_sentence_total, 1)
            )

            # Harmonic mean balances claim coverage and sentence precision.
            f1_score = (
                2 * recall_score * precision_score
                / max(recall_score + precision_score, 1e-8)
            )

            # Retain recall as the main signal, while allowing precision
            # to improve the ranking of concise evidence sentences.
            relevance_score = (
                0.70 * recall_score + 0.30 * f1_score
            )

            if relevance_score < self.min_relevance_for_evidence:
                continue

            ranked_sentences.append({
                "text": sentence,
                "shared_count": shared_count,
                "phrase_matches": phrase_matches,
                "relevance_score": round(relevance_score, 4),
                "precision_score": round(precision_score, 4)
            })

        ranked_sentences.sort(
            key=lambda item: (
                item["relevance_score"],
                item["phrase_matches"],
                item["shared_count"],
                item["precision_score"]
            ),
            reverse=True
        )

        return ranked_sentences[:self.max_evidence_sentences]

    def predict_nli(
        self,
        claim: str,
        evidence_sentence: str
    ) -> Dict:

        self._load_model()

        import torch

        logits = self.model.predict(
            [(evidence_sentence, claim)],
            apply_softmax=False
        )

        probabilities = torch.softmax(
            torch.as_tensor(logits),
            dim=1
        )[0]

        scores = {
            str(self.label_mapping[index]).lower():
                float(probabilities[index])
            for index in range(len(probabilities))
        }

        return {
            "entailment": scores.get("entailment", 0.0),
            "contradiction": scores.get("contradiction", 0.0),
            "neutral": scores.get("neutral", 0.0)
        }

    def verify_claim(
        self,
        claim: str,
        evidence: str,
        claim_type: str = "DOCUMENTED_FACT"
    ) -> Dict:

        claim = self.clean_claim(claim)

        empty_result = {
            "claim": claim,
            "status": "INSUFFICIENT_EVIDENCE",
            "confidence": 0.0,
            "entailment_score": 0.0,
            "contradiction_score": 0.0,
            "neutral_score": 0.0,
            "raw_entailment_score": 0.0,
            "raw_contradiction_score": 0.0,
            "raw_neutral_score": 0.0,
            "evidence_sentences": []
        }

        if not claim or not evidence or not evidence.strip():
            return empty_result

        selected_sentences = self.rank_evidence_sentences(
            claim,
            evidence
        )

        if not selected_sentences:
            empty_result["diagnostic_reason"] = "NO_MATCHING_EVIDENCE"
            empty_result["message"] = (
                "No sufficiently relevant evidence sentences found."
            )
            return empty_result

        claim_is_hedged = self.is_hedged_sentence(claim)
        claim_is_user_state = claim_type == "USER_STATE_CLAIM"
        claim_is_documented_possibility = claim_type == "DOCUMENTED_POSSIBILITY"
        claim_is_normative_requirement = (
            claim_type == "DOCUMENTED_FACT"
            and self.is_normative_sentence(claim)
        )

        best_relevance = max(
            item["relevance_score"]
            for item in selected_sentences
        )

        sentence_results = []
        suppression_reasons = []

        for sentence_item in selected_sentences:

            sentence = sentence_item["text"]
            relevance = sentence_item["relevance_score"]

            evidence_type = self.classify_evidence_sentence(
                sentence
            )

            scores = self.predict_nli(
                claim=claim,
                evidence_sentence=sentence
            )

            suppressed_for_contradiction = False
            suppressed_for_entailment = False

            reasons = []

            # 1. Linguistic evidence-type guards.

            if evidence_type == "IMPERATIVE_INSTRUCTION":

                suppressed_for_contradiction = True

                if (
                    claim_is_documented_possibility
                    or claim_is_normative_requirement
                ):
                    if scores["entailment"] < self.entailment_threshold:
                        norm_sentence = self._normalize_imperative_to_requirement(
                            sentence
                        )
                        norm_scores = self.predict_nli(
                            claim=claim,
                            evidence_sentence=norm_sentence
                        )
                        if norm_scores["entailment"] > scores["entailment"]:
                            scores["entailment"] = norm_scores["entailment"]
                            scores["neutral"] = norm_scores["neutral"]

                    reasons.append(
                        "Evidence is an instruction describing a requirement; "
                        "it can support a documented requirement or possibility "
                        "without contradicting or proving user instance state."
                    )
                else:
                    suppressed_for_entailment = True
                    reasons.append(
                        "Evidence is an instruction, not a factual statement "
                        "about the current resource state."
                    )

            elif evidence_type == "MIXED_INSTRUCTION_AND_FACT":

                # A mixed sentence may contain useful factual information.
                # Allow NLI to evaluate support, but never let the entire
                # instruction produce a contradiction.
                suppressed_for_contradiction = True

                reasons.append(
                    "Mixed instruction and factual explanation: "
                    "contradiction is suppressed, but factual support "
                    "can still be evaluated."
                )

            elif evidence_type == "HEDGED_POSSIBILITY":

                suppressed_for_contradiction = True

                if not (claim_is_hedged or claim_is_documented_possibility):
                    suppressed_for_entailment = True

                reasons.append(
                    "Evidence expresses uncertainty and cannot establish "
                    "a definitive contradiction."
                )

            elif (
                evidence_type == "NORMATIVE_REQUIREMENT"
                and (claim_is_user_state or claim_is_documented_possibility)
            ):

                suppressed_for_contradiction = True
                if claim_is_user_state:
                    suppressed_for_entailment = True

                reasons.append(
                    "A normative requirement does not establish the "
                    "actual state of the user's resource."
                )

            elif evidence_type == "OPTION_OR_CAPABILITY":

                if claim_is_user_state:
                    suppressed_for_contradiction = True
                    suppressed_for_entailment = True
                    reasons.append(
                        "An available capability does not establish the "
                        "current state of the user's resource."
                    )
                elif scores["entailment"] < self.entailment_threshold:
                    norm_cap = self._normalize_capability_sentence(sentence)
                    if norm_cap and norm_cap != sentence:
                        norm_scores = self.predict_nli(
                            claim=claim,
                            evidence_sentence=norm_cap
                        )
                        if norm_scores["entailment"] > scores["entailment"]:
                            scores["entailment"] = norm_scores["entailment"]
                            scores["neutral"] = norm_scores["neutral"]

            if claim_is_user_state and not suppressed_for_contradiction:
                suppressed_for_contradiction = True
                reasons.append(
                    "General AWS documentation cannot contradict "
                    "the current state of the user's resource."
                )

            if (
                claim_is_hedged
                and not suppressed_for_contradiction
                and re.search(r"\bby default\b", sentence, re.IGNORECASE)
            ):
                suppressed_for_contradiction = True
                reasons.append(
                    "Default-behavior documentation does not contradict "
                    "a hedged possibility about resource configuration."
                )

            # 2. Connection-mode compatibility (applies to both support and
            # contradiction) and relevance guards.
            claim_modes = self.detect_connection_modes(claim)
            evidence_modes = self.detect_connection_modes(sentence)

            if (
                claim_modes
                and evidence_modes
                and claim_modes.isdisjoint(evidence_modes)
            ):
                suppressed_for_contradiction = True
                suppressed_for_entailment = True
                reasons.append(
                    "Evidence refers to a different AWS connection mode "
                    "and cannot support or contradict the claim."
                )

            if not suppressed_for_contradiction:
                # An affirmative option/capability sentence without negation
                # (e.g. "can be used with an instance ID") does not contradict
                # a requirement or version restriction on another aspect.
                has_negation = bool(
                    re.search(
                        r"\b(?:not|no|never|cannot|can't|without|doesn't|does not|"
                        r"don't|do not|isn't|is not|unable|impossible)\b",
                        sentence,
                        re.IGNORECASE,
                    )
                )
                claim_has_negation = bool(
                    re.search(
                        r"\b(?:not|no|never|cannot|can't|without|doesn't|does not|"
                        r"don't|do not|isn't|is not|unable|impossible)\b",
                        claim,
                        re.IGNORECASE,
                    )
                )
                is_cli_snippet = bool(
                    re.match(r"^\s*(?:aws|ssh|scp|chmod|sudo)\s+", sentence, re.IGNORECASE)
                    or re.search(r"\s--[a-z0-9-]+\b", sentence)
                )
                is_infinitive_heading = bool(
                    re.match(r"^\s*To\s+[a-z]+\b", sentence)
                    and "," not in sentence
                )
                if is_cli_snippet or is_infinitive_heading:
                    suppressed_for_contradiction = True
                    reasons.append(
                        "Evidence is a CLI command example or heading fragment "
                        "and cannot establish a contradiction."
                    )
                elif (
                    (
                        evidence_type == "OPTION_OR_CAPABILITY"
                        or re.search(
                            r"\b(?:designed to allow|allows? (?:customers|users) to)\b",
                            sentence,
                            re.IGNORECASE,
                        )
                    )
                    and not has_negation
                ):
                    suppressed_for_contradiction = True
                    reasons.append(
                        "Evidence describes an affirmative capability/option "
                        "and does not contradict a requirement or restriction."
                    )
                elif (
                    claim_is_documented_possibility
                    and not has_negation
                    and not re.search(
                        r"\b(?:only|never|always|must|required|cannot|can't|no way)\b",
                        sentence,
                        re.IGNORECASE,
                    )
                ):
                    suppressed_for_contradiction = True
                    reasons.append(
                        "Affirmative documentation does not contradict a "
                        "documented possibility."
                    )
                elif (
                    self._VERSION_CONSTRAINT_PATTERN.search(claim)
                    and not self._VERSION_CONSTRAINT_PATTERN.search(sentence)
                    and not has_negation
                ):
                    suppressed_for_contradiction = True
                    reasons.append(
                        "Evidence does not address the version requirement in "
                        "the claim and cannot contradict it."
                    )

            if not suppressed_for_contradiction:

                if relevance < self.min_relevance_for_contradiction:

                    suppressed_for_contradiction = True

                    reasons.append(
                        f"Relevance ({relevance:.2f}) is below the "
                        f"contradiction threshold "
                        f"({self.min_relevance_for_contradiction:.2f})."
                    )

                elif (
                    best_relevance >= self.high_relevance_threshold
                    and (
                        best_relevance - relevance
                    ) > self.max_relevance_gap_for_contradiction
                ):

                    suppressed_for_contradiction = True

                    reasons.append(
                        "Evidence is substantially less relevant than "
                        "the best matching sentence."
                    )

            has_sufficient_support_relevance = (
                relevance >= self.min_relevance_for_support
                or (
                    scores["entailment"] >= self.high_entailment_threshold
                    and relevance >= self.minimum_relevance_for_high_entailment
                )
            )

            if (
                not suppressed_for_entailment
                and not has_sufficient_support_relevance
            ):

                suppressed_for_entailment = True

                reasons.append(
                    f"Relevance ({relevance:.2f}) is below the "
                    f"support threshold "
                    f"({self.min_relevance_for_support:.2f})."
                )

            suppression_reason = " ".join(reasons)

            for reason in reasons:

                if reason not in suppression_reasons:
                    suppression_reasons.append(reason)

            sentence_results.append({
                "sentence": sentence,
                "relevance_score": relevance,
                "precision_score": sentence_item.get(
                    "precision_score", 0.0
                ),
                "shared_count": sentence_item.get(
                    "shared_count", 0
                ),
                "evidence_type": evidence_type,
                "eligible_for_support": not suppressed_for_entailment,
                "eligible_for_contradiction": (
                    not suppressed_for_contradiction
                ),
                "suppressed_for_contradiction": (
                    suppressed_for_contradiction
                ),
                "suppressed_for_entailment": (
                    suppressed_for_entailment
                ),
                "suppression_reason": suppression_reason,
                **scores
            })

        # 3. Raw NLI scores are retained for diagnostics only.

        raw_entailment_score = max(
            item["entailment"] for item in sentence_results
        )

        raw_contradiction_score = max(
            item["contradiction"] for item in sentence_results
        )

        raw_neutral_score = max(
            item["neutral"] for item in sentence_results
        )

        # 4. Determine which individual evidence sentences qualify.

        supporting_items = [
            item for item in sentence_results
            if (
                item["eligible_for_support"]
                and item["entailment"] > item["contradiction"]
                and (
                    item["entailment"] >= self.entailment_threshold
                    or (
                        item["relevance_score"]
                        >= self.high_relevance_threshold
                        and item["entailment"]
                        >= self.high_relevance_entailment_threshold
                        and item["entailment"] > item["neutral"]
                        and item["contradiction"] < 0.25
                    )
                )
            )
        ]

        contradicting_items = [
            item for item in sentence_results
            if (
                item["eligible_for_contradiction"]
                and item["contradiction"]
                >= self.contradiction_threshold
                and item["contradiction"] > item["entailment"]
            )
        ]

        # 5. Aggregate only eligible evidence scores.

        eligible_entailment_scores = [
            item["entailment"]
            for item in sentence_results
            if item["eligible_for_support"]
        ]

        eligible_contradiction_scores = [
            item["contradiction"]
            for item in sentence_results
            if item["eligible_for_contradiction"]
        ]

        entailment_score = (
            max(eligible_entailment_scores)
            if eligible_entailment_scores
            else 0.0
        )

        contradiction_score = (
            max(eligible_contradiction_scores)
            if eligible_contradiction_scores
            else 0.0
        )

        # Neutral is retained as a diagnostic score, not confidence.
        neutral_score = raw_neutral_score

        has_entailment = bool(supporting_items)
        has_contradiction = bool(contradicting_items)

        # 5b. Multi-sentence synthesis: if no single sentence entails the claim
        # on its own, check whether the combined top candidate sentences do.
        # Include sentences that passed linguistic/connection-mode guards even
        # if their individual relevance was below min_relevance_for_support,
        # because each half of a synthesized claim naturally has lower recall.
        if not has_entailment and not has_contradiction:
            eligible_support_items = [
                item for item in sentence_results
                if (
                    item["eligible_for_support"]
                    or (
                        "different AWS connection mode" not in item.get("suppression_reason", "")
                        and "not a factual statement" not in item.get("suppression_reason", "")
                        and "actual state of the user's resource" not in item.get("suppression_reason", "")
                        and "expresses uncertainty" not in item.get("suppression_reason", "")
                        and item["relevance_score"] >= self.minimum_relevance_for_high_entailment
                    )
                )
            ]
            if len(eligible_support_items) >= 2:
                combined_premise = " ".join(
                    item["sentence"] for item in eligible_support_items
                )
                combined_scores = self.predict_nli(
                    claim=claim,
                    evidence_sentence=combined_premise
                )
                if (
                    combined_scores["entailment"] >= self.entailment_threshold
                    and combined_scores["entailment"] > combined_scores["contradiction"]
                    and combined_scores["contradiction"] < 0.25
                ):
                    supporting_items = [
                        {
                            "sentence": combined_premise,
                            "relevance_score": max(
                                item["relevance_score"]
                                for item in eligible_support_items
                            ),
                            "entailment": combined_scores["entailment"],
                            "contradiction": combined_scores["contradiction"],
                            "neutral": combined_scores["neutral"],
                        }
                    ]
                    has_entailment = True
                    entailment_score = max(
                        entailment_score,
                        combined_scores["entailment"]
                    )
                    raw_entailment_score = max(
                        raw_entailment_score,
                        combined_scores["entailment"]
                    )

        # 6. Resolve conflicting evidence using relevance.

        if has_entailment and has_contradiction:

            best_support_relevance = max(
                item["relevance_score"]
                for item in supporting_items
            )

            best_contradiction_relevance = max(
                item["relevance_score"]
                for item in contradicting_items
            )

            relevance_gap = (
                best_support_relevance - best_contradiction_relevance
            )

            if (
                relevance_gap
                >= self.max_relevance_gap_for_contradiction
            ):

                contradicting_items = []
                has_contradiction = False
                contradiction_score = 0.0

            elif (
                -relevance_gap
                >= self.max_relevance_gap_for_contradiction
            ):

                supporting_items = []
                has_entailment = False
                entailment_score = 0.0

        # 7. Final status and diagnostic category.

        message = ""
        diagnostic_reason = ""

        if has_entailment and not has_contradiction:

            status = "SUPPORTED"
            diagnostic_reason = "SUPPORTED"

            confidence = max(
                item["entailment"]
                for item in supporting_items
            )

            entailment_score = confidence

        elif has_contradiction and not has_entailment:

            status = "CONTRADICTED"
            diagnostic_reason = "CONTRADICTED"

            confidence = max(
                item["contradiction"]
                for item in contradicting_items
            )

            contradiction_score = confidence

        else:

            status = "INSUFFICIENT_EVIDENCE"

            # An insufficient result must not report a high confidence
            # merely because the NLI model produced a high neutral score.
            confidence = 0.0

            if has_entailment and has_contradiction:

                diagnostic_reason = "CONFLICTING_EVIDENCE"
                message = (
                    "Conflicting relevant evidence sentences support "
                    "and contradict the claim."
                )

            elif suppression_reasons:

                has_any_eligible_support = any(
                    item["eligible_for_support"] for item in sentence_results
                )
                joined_reasons = " ".join(suppression_reasons)
                message = joined_reasons
                if "different AWS connection mode" in joined_reasons:
                    diagnostic_reason = "CONNECTION_MODE_MISMATCH"
                elif has_any_eligible_support:
                    diagnostic_reason = "NEUTRAL_EVIDENCE"
                elif (
                    "not a factual statement" in joined_reasons
                    or "actual state of the user's resource" in joined_reasons
                ):
                    diagnostic_reason = "INSTRUCTION_SUPPRESSED"
                elif "below the support threshold" in joined_reasons:
                    diagnostic_reason = "RELEVANCE_BELOW_THRESHOLD"
                else:
                    diagnostic_reason = "NEUTRAL_EVIDENCE"

            else:

                diagnostic_reason = "NEUTRAL_EVIDENCE"
                message = (
                    "No sufficiently strong supporting or contradicting "
                    "evidence was found."
                )

        result = {
            "claim": claim,
            "status": status,
            "diagnostic_reason": diagnostic_reason,
            "confidence": round(confidence, 4),
            "entailment_score": round(entailment_score, 4),
            "contradiction_score": round(contradiction_score, 4),
            "neutral_score": round(neutral_score, 4),
            "raw_entailment_score": round(
                raw_entailment_score, 4
            ),
            "raw_contradiction_score": round(
                raw_contradiction_score, 4
            ),
            "raw_neutral_score": round(
                raw_neutral_score, 4
            ),
            "evidence_sentences": sentence_results
        }

        if message:
            result["message"] = message

        return result

    def print_report(self, results: List[Dict]):

        print("\n========== CLAIM VERIFICATION ==========\n")

        for index, result in enumerate(results, start=1):

            print(f"Claim {index}: {result['claim']}")
            print("Status:", result["status"])
            print("Confidence:", result["confidence"])

            print(
                "Entailment:",
                result.get("entailment_score", 0.0)
            )

            print(
                "Contradiction:",
                result.get("contradiction_score", 0.0)
            )

            print(
                "Neutral:",
                result.get("neutral_score", 0.0)
            )

            if result.get("message"):
                print("Message:", result["message"])

            print("Selected evidence:")

            for item in result.get("evidence_sentences", []):

                print(
                    f"  - {item['sentence']}"
                )

                print(
                    f"    Type: {item.get('evidence_type')}, "
                    f"Relevance: {item.get('relevance_score')}, "
                    f"Entailment: {item.get('entailment')}, "
                    f"Contradiction: {item.get('contradiction')}"
                )

                if item.get("suppression_reason"):
                    print(
                        "    Guard:",
                        item["suppression_reason"]
                    )

            print("-" * 50)

        print("\n========== VERIFICATION COMPLETE ==========")
