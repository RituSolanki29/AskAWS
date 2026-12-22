
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.verification.claim_verifier import ClaimVerifier
from app.verification.answer_verifier import AnswerVerifier


def test_evidence_classification():
    print("\n========== 1. EVIDENCE SENTENCE CLASSIFICATION ==========\n")

    cases = [
        (
            "Check that your instance has passed its status checks.",
            "IMPERATIVE_INSTRUCTION"
        ),
        (
            "Ensure that the security group associated with your instance allows incoming SSH traffic from your IP address.",
            "IMPERATIVE_INSTRUCTION"
        ),
        (
            "If you cannot connect, verify that your route table has a route to the internet gateway.",
            "IMPERATIVE_INSTRUCTION"
        ),
        (
            "Make sure that your private key file has the correct permissions.",
            "IMPERATIVE_INSTRUCTION"
        ),
        (
            "Open the Amazon EC2 console and select your instance.",
            "IMPERATIVE_INSTRUCTION"
        ),
        (
            "Run chmod 400 my-key-pair.pem to restrict permissions.",
            "IMPERATIVE_INSTRUCTION"
        ),
        (
            "You should check the network ACL rules for the subnet.",
            "IMPERATIVE_INSTRUCTION"
        ),
        (
            "Your local computer might have an SSH client installed by default.",
            "HEDGED_POSSIBILITY"
        ),
        (
            "However, there can still be a way to connect to instances for which you've lost the private key.",
            "HEDGED_POSSIBILITY"
        ),
        (
            "Connection timeouts may indicate a firewall or security group issue.",
            "HEDGED_POSSIBILITY"
        ),
        (
            "SSH access could be blocked by a local corporate firewall.",
            "HEDGED_POSSIBILITY"
        ),
        (
            "The security group attached to an EC2 instance must allow inbound SSH traffic on TCP port 22 from the client's IP address.",
            "NORMATIVE_REQUIREMENT"
        ),
        (
            "Amazon EC2 doesn't keep a copy of your private key.",
            "FACTUAL_STATEMENT"
        ),
        (
            "There is no way to recover a private key if you lose it.",
            "FACTUAL_STATEMENT"
        ),
        (
            "Start time is recorded in UTC.",
            "FACTUAL_STATEMENT"
        ),
        (
            "Check results are displayed in the EC2 console.",
            "FACTUAL_STATEMENT"
        ),
        (
            "Open ports allow inbound network traffic to the instance.",
            "FACTUAL_STATEMENT"
        ),
        (
            "Test connections fail when the subnet has no internet route.",
            "FACTUAL_STATEMENT"
        ),
        (
            "Check the instance has passed its status checks.",
            "IMPERATIVE_INSTRUCTION"
        ),
        (
            "Check your instance is running before connecting.",
            "IMPERATIVE_INSTRUCTION"
        ),
        (
            "Allow incoming SSH traffic from your IP address.",
            "IMPERATIVE_INSTRUCTION"
        ),
        (
            "A user's local computer most likely has an SSH client installed by default.",
            "HEDGED_POSSIBILITY"
        ),
        (
            "As an alternative to key pairs, you can use AWS Systems Manager Session Manager to connect to your instance with an interactive browser-based shell.",
            "OPTION_OR_CAPABILITY"
        ),
        (
            "If you get an error when using these commands, make sure that you're using AWS CLI version 2, because the ssh command is only available in this major version.",
            "MIXED_INSTRUCTION_AND_FACT"
        ),
    ]

    passed = 0
    for sentence, expected in cases:
        actual = ClaimVerifier.classify_evidence_sentence(sentence)
        ok = actual == expected
        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] expected={expected:<22} actual={actual:<22} | {sentence[:70]}")

    print(f"\nClassification tests passed: {passed}/{len(cases)}")
    return passed, len(cases)


def test_nli_evaluation_dataset(claim_verifier: ClaimVerifier):
    print("\n========== 2. NLI & GUARD EVALUATION DATASET ==========\n")

    test_cases = [
        # --- The 3 exact examples reported by the user ---
        {
            "name": "Example A: Status checks (imperative evidence)",
            "claim": "The instance has not passed its status checks, so it is not yet ready to accept connections.",
            "evidence": "Check that your instance has passed its status checks.",
            "claim_type": "POSSIBLE_CAUSE",
            "expected": "INSUFFICIENT_EVIDENCE",
        },
        {
            "name": "Example B: Security group (imperative evidence)",
            "claim": "The security group attached to the instance does not allow inbound TCP 22.",
            "evidence": "Ensure that the security group associated with your instance allows incoming SSH traffic from your IP address.",
            "claim_type": "POSSIBLE_CAUSE",
            "expected": "INSUFFICIENT_EVIDENCE",
        },
        {
            "name": "Example C: SSH client (hedged 'might' evidence)",
            "claim": "Your local computer does not have an SSH client installed.",
            "evidence": "Your local computer might have an SSH client installed by default.",
            "claim_type": "POSSIBLE_CAUSE",
            "expected": "INSUFFICIENT_EVIDENCE",
        },
        {
            "name": "Example C as DOCUMENTED_FACT (hedged 'might' evidence)",
            "claim": "Your local computer does not have an SSH client installed.",
            "evidence": "Your local computer might have an SSH client installed by default.",
            "claim_type": "DOCUMENTED_FACT",
            "expected": "INSUFFICIENT_EVIDENCE",
        },
        # --- Imperative must not falsely entail factual instance state ---
        {
            "name": "Imperative cannot confirm passed status checks",
            "claim": "Your instance has passed its status checks.",
            "evidence": "Check that your instance has passed its status checks.",
            "claim_type": "DOCUMENTED_FACT",
            "expected": "INSUFFICIENT_EVIDENCE",
        },
        # --- Normative requirement vs USER_STATE_CLAIM vs DOCUMENTED_FACT ---
        {
            "name": "Possible cause violating normative rule != contradiction",
            "claim": "The security group attached to the instance does not allow inbound TCP 22.",
            "evidence": "The security group attached to an EC2 instance must allow inbound SSH traffic on TCP port 22 from the client's IP address.",
            "claim_type": "USER_STATE_CLAIM",
            "expected": "INSUFFICIENT_EVIDENCE",
        },
        {
            "name": "Documented fact contradicting normative rule == CONTRADICTED",
            "claim": "The EC2 security group must allow inbound SSH traffic on TCP port 443.",
            "evidence": "The security group attached to an EC2 instance must allow inbound SSH traffic on TCP port 22 from the client's IP address.",
            "claim_type": "DOCUMENTED_FACT",
            "expected": "CONTRADICTED",
        },
        {
            "name": "Documented fact matching normative rule == SUPPORTED",
            "claim": "The EC2 security group must allow inbound SSH traffic on TCP port 22.",
            "evidence": "The security group attached to an EC2 instance must allow inbound SSH traffic on TCP port 22 from the client's IP address.",
            "claim_type": "DOCUMENTED_FACT",
            "expected": "SUPPORTED",
        },
        # --- Standard factual support / contradiction / neutral ---
        {
            "name": "Exact factual match",
            "claim": "Amazon EC2 doesn't keep a copy of your private key.",
            "evidence": "Amazon EC2 doesn't keep a copy of your private key. There is no way to recover a private key if you lose it.",
            "claim_type": "DOCUMENTED_FACT",
            "expected": "SUPPORTED",
        },
        {
            "name": "Paraphrased factual match",
            "claim": "EC2 does not store a copy of your private key.",
            "evidence": "Amazon EC2 doesn't keep a copy of your private key. There is no way to recover a private key if you lose it.",
            "claim_type": "DOCUMENTED_FACT",
            "expected": "SUPPORTED",
        },
        {
            "name": "Clear factual contradiction (DOCUMENTED_FACT)",
            "claim": "Amazon EC2 stores a copy of every user's private key.",
            "evidence": "Amazon EC2 doesn't keep a copy of your private key. There is no way to recover a private key if you lose it.",
            "claim_type": "DOCUMENTED_FACT",
            "expected": "CONTRADICTED",
        },
        {
            "name": "Clear factual contradiction even inside POSSIBLE_CAUSE",
            "claim": "Amazon EC2 stores a copy of every user's private key.",
            "evidence": "Amazon EC2 doesn't keep a copy of your private key. There is no way to recover a private key if you lose it.",
            "claim_type": "POSSIBLE_CAUSE",
            "expected": "CONTRADICTED",
        },
        {
            "name": "Lost private key contradiction",
            "claim": "You can easily recover a lost EC2 private key from AWS.",
            "evidence": "Amazon EC2 doesn't keep a copy of your private key. There is no way to recover a private key if you lose it.",
            "claim_type": "DOCUMENTED_FACT",
            "expected": "CONTRADICTED",
        },
        {
            "name": "Unrelated claim (insufficient evidence)",
            "claim": "Every EC2 instance must have an Elastic IP address to use SSH.",
            "evidence": "The security group attached to an EC2 instance must allow inbound SSH traffic on TCP port 22 from the client's IP address.",
            "claim_type": "DOCUMENTED_FACT",
            "expected": "INSUFFICIENT_EVIDENCE",
        },
        # --- Hedged claim supported by hedged evidence ---
        {
            "name": "Hedged claim matching hedged evidence",
            "claim": "Your local computer might already have an SSH client installed.",
            "evidence": "Your local computer might have an SSH client installed by default.",
            "claim_type": "DOCUMENTED_FACT",
            "expected": "SUPPORTED",
        },
        # --- Mixed chunk: hedged sentence must not block factual sentence ---
        {
            "name": "Mixed chunk preserves factual contradiction",
            "claim": "Amazon EC2 keeps a backup copy of your private key.",
            "evidence": "Amazon EC2 doesn't keep a copy of your private key. However, there can still be a way to connect to instances for which you've lost the private key.",
            "claim_type": "DOCUMENTED_FACT",
            "expected": "CONTRADICTED",
        },
        # --- New regression tests from latest live run ---
        {
            "name": "Session Manager supported despite unrelated RSA sentence",
            "claim": "Session Manager provides browser-based access.",
            "evidence": (
                "As an alternative to key pairs, you can use AWS Systems Manager "
                "Session Manager to connect to your instance with an interactive "
                "browser-based shell or the AWS Command Line Interface (AWS CLI). "
                "Amazon EC2 supports 2048-bit SSH-2 RSA keys for Linux and Windows instances."
            ),
            "claim_type": "DOCUMENTED_FACT",
            "expected": "SUPPORTED",
        },
        {
            "name": "Glued PDF heading before imperative security group rule",
            "claim": "The security group attached to the instance does not allow inbound SSH traffic.",
            "evidence": (
                "When using the CLI or SSH to connect to an instance Ensure that "
                "the security group associated with your instance allows inbound "
                "SSH tra\ufb03c on port 22 from your IP address."
            ),
            "claim_type": "POSSIBLE_CAUSE",
            "expected": "INSUFFICIENT_EVIDENCE",
        },
        {
            "name": "Glued PDF heading before Session Manager definition",
            "claim": "AWS Systems Manager Session Manager provides interactive browser-based access to your EC2 instance.",
            "evidence": (
                "Connect to your Amazon EC2 instance using Session Manager "
                "Session Manager is a fully-managed AWS Systems Manager capability "
                "for managing your Amazon EC2 instances through an interactive, "
                "browser-based shell, or through the AWS CLI."
            ),
            "claim_type": "DOCUMENTED_FACT",
            "expected": "SUPPORTED",
        },
        {
            "name": "Hedged 'most likely' SSH client evidence != contradiction",
            "claim": "Your local computer does not have an SSH client installed.",
            "evidence": "A user's local computer most likely has an SSH client installed by default.",
            "claim_type": "USER_STATE_CLAIM",
            "expected": "INSUFFICIENT_EVIDENCE",
        },
        {
            "name": "General 'you can use' option != contradiction for USER_STATE_CLAIM",
            "claim": "Your local computer does not have an SSH client installed.",
            "evidence": "You can use Secure Shell (SSH) to connect to your Linux instance from your local computer.",
            "claim_type": "USER_STATE_CLAIM",
            "expected": "INSUFFICIENT_EVIDENCE",
        },
        {
            "name": "Mixed instruction + fact supports SSH CLI v2 claim",
            "claim": "The ssh command is only available in AWS CLI version 2.",
            "evidence": (
                "If you get an error when using these commands, make sure that "
                "you're using AWS CLI version 2, because the ssh command is only "
                "available in this major version."
            ),
            "claim_type": "DOCUMENTED_FACT",
            "expected": "SUPPORTED",
        },
        {
            "name": "High entailment (>=0.85) qualifies at moderate relevance (>=0.25)",
            "claim": "If the SSH command is not recognized on your computer, install an SSH client.",
            "evidence": "If your computer doesn't recognize the command, you must install an SSH client.",
            "claim_type": "DOCUMENTED_FACT",
            "expected": "SUPPORTED",
        },
    ]

    passed = 0
    for test in test_cases:
        result = claim_verifier.verify_claim(
            claim=test["claim"],
            evidence=test["evidence"],
            claim_type=test["claim_type"]
        )
        actual = result["status"]
        expected = test["expected"]
        ok = actual == expected
        if ok:
            passed += 1
        tag = "PASS" if ok else "FAIL"
        print(
            f"[{tag}] {test['name']}: expected={expected}, actual={actual} "
            f"(eff_ent={result['entailment_score']}, eff_con={result['contradiction_score']}, "
            f"raw_con={result['raw_contradiction_score']})"
        )
        if result.get("message"):
            print(f"       note: {result['message']}")

    print(f"\nNLI evaluation tests passed: {passed}/{len(test_cases)}")
    return passed, len(test_cases)


def test_full_12_citation_extraction(answer_verifier: AnswerVerifier):
    print("\n========== 3. 12-CITATION EXTRACTION & SECTION CONTEXT ==========\n")

    retrieved_chunks = [
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1565,
            "chunk_id": 1,
            "text": (
                "Check that your instance has passed its status checks. "
                "Ensure that the security group associated with your instance "
                "allows incoming SSH traffic from your IP address. "
                "Verify that you are connecting with the correct user name. "
                "Your local computer might have an SSH client installed by default."
            )
        },
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1564,
            "chunk_id": 2,
            "text": (
                "Amazon EC2 doesn't keep a copy of your private key. "
                "There is no way to recover a private key if you lose it. "
                "Use chmod 400 to set the permissions on your private key file."
            )
        }
    ]

    answer = """
## 1. Problem Understanding
You cannot connect to your EC2 instance over SSH.

## 2. Possible Causes

| Possible Cause | Details | Citation |
|---|---|---|
| Status checks | The instance has not passed its status checks, so it is not yet ready to accept connections. | [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1565] |
| Security group | The security group attached to the instance does not allow inbound TCP 22. | [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1565] |
| SSH client | Your local computer does not have an SSH client installed. | [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1565] |
| Private key lost | The private key file was lost or misplaced. | [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1564] |
| Wrong username | You may be using an incorrect SSH username for the AMI. | [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1565] |

## 3. Troubleshooting Steps

1. **Check instance status checks**: Verify that your instance has passed both status checks.
   *Citation*: [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1565]

2. **Review security group rules**: Ensure that the security group allows inbound SSH traffic on port 22 from your IP address.
   *Citation*: [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1565]

3. **SSH client availability**: Confirm that your local computer has an SSH client installed.
   **Citation**: [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1565]

4. **Check private key permissions**
   Run the following command to restrict permissions on your key file:
   ```bash
   chmod 400 my-key-pair.pem
   ```
   *Citation:* [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1564]

5. **Verify the username**: Make sure you are using the correct user name for your AMI.
   *Citation*: [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1565]

6. Amazon EC2 doesn't keep a copy of your private key. *Citation*: [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1564]

7. **Check connectivity again**
   Try connecting via SSH after updating the security group.
   *Citation*: [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1565]
"""

    result = answer_verifier.verify(answer, retrieved_chunks)

    checks = [
        ("total_citations == 12", result["total_citations"] == 12, result["total_citations"]),
        ("total_claims == 12", result["total_claims"] == 12, result["total_claims"]),
        ("unextracted == 0", result["unextracted"] == 0, result["unextracted"]),
        ("contradicted == 0", result["contradicted"] == 0, result["contradicted"]),
        ("possible_causes == 5", result["possible_causes"] == 5, result["possible_causes"]),
        ("supported == 1 (EC2 private key fact in step 6)", result["supported"] == 1, result["supported"]),
        ("not_fact_checked == 6 (6 imperative steps)", result["not_fact_checked"] == 6, result["not_fact_checked"]),
        ("insufficient == 5 (5 possible causes)", result["insufficient"] == 5, result["insufficient"]),
        (
            "step 3 (**Citation**:) stays in TROUBLESHOOTING_STEPS/RECOMMENDATION",
            result["claim_results"][7]["section"] == "TROUBLESHOOTING_STEPS"
            and result["claim_results"][7]["claim_type"] == "RECOMMENDATION",
            f"{result['claim_results'][7]['section']}/{result['claim_results'][7]['claim_type']}"
        ),
    ]

    print("Extracted claims:")
    for idx, item in enumerate(result["claim_results"], start=1):
        print(
            f"  {idx:2d}. [{item['section']:<21}] [{item['claim_type']:<15}] "
            f"[{item['status']:<21}] {item['claim']}"
        )

    print()
    passed = 0
    for label, ok, actual in checks:
        if ok:
            passed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label} (actual={actual})")

    print(f"\n12-citation extraction tests passed: {passed}/{len(checks)}")
    return passed, len(checks)


def test_inline_and_reference_edge_cases(answer_verifier: AnswerVerifier):
    print("\n========== 4. INLINE & REFERENCE EDGE CASES ==========\n")

    retrieved_chunks = [
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1564,
            "chunk_id": 1,
            "text": "Amazon EC2 doesn't keep a copy of your private key. There is no way to recover a private key if you lose it."
        },
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1565,
            "chunk_id": 2,
            "text": "Check that your instance has passed its status checks."
        }
    ]

    answer = """
## 1. Problem Understanding
Amazon EC2 doesn't keep a copy of your private key. [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1564] There is no way to recover a private key if you lose it. [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1564] [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1565]

## 5. References
- [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1564]
"""

    result = answer_verifier.verify(answer, retrieved_chunks)
    claims = result["claim_results"]

    checks = [
        ("4 citations extracted", len(claims) == 4, len(claims)),
        ("1st claim isolated", claims[0]["claim"] == "Amazon EC2 doesn't keep a copy of your private key.", claims[0]["claim"]),
        ("2nd claim isolated", claims[1]["claim"] == "There is no way to recover a private key if you lose it.", claims[1]["claim"]),
        ("3rd consecutive citation reuses 2nd claim", claims[2]["claim"] == "There is no way to recover a private key if you lose it.", claims[2]["claim"]),
        ("4th citation classified as REFERENCE", claims[3]["claim_type"] == "REFERENCE" and claims[3]["section"] == "REFERENCES", f"{claims[3]['section']}/{claims[3]['claim_type']}"),
        ("0 unextracted", result["unextracted"] == 0, result["unextracted"]),
    ]

    passed = 0
    for label, ok, actual in checks:
        if ok:
            passed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label} (actual={actual})")

    print(f"\nEdge case tests passed: {passed}/{len(checks)}")
    return passed, len(checks)


def test_aggregation_priority(claim_verifier: ClaimVerifier):
    print("\n========== 5. RELEVANCE-GATED AGGREGATION (0.621 vs UNRELATED) ==========\n")

    original_predict = claim_verifier.predict_nli

    def fake_predict(claim, evidence_sentence):
        if "disables" in evidence_sentence:
            return {"entailment": 0.001, "contradiction": 0.995, "neutral": 0.004}
        if "Session Manager" in evidence_sentence:
            return {"entailment": 0.621, "contradiction": 0.01, "neutral": 0.369}
        return {"entailment": 0.001, "contradiction": 0.995, "neutral": 0.004}

    claim_verifier.predict_nli = fake_predict
    try:
        # Case 1: High-relevance 0.621 support + low-relevance unrelated RSA contradiction
        res1 = claim_verifier.verify_claim(
            claim="Session Manager provides interactive browser-based access.",
            evidence=(
                "As an alternative to key pairs, you can use AWS Systems Manager "
                "Session Manager to connect to your instance with an interactive "
                "browser-based shell. "
                "Amazon EC2 supports interactive SSH-2 RSA keys for browser instances."
            ),
            claim_type="DOCUMENTED_FACT"
        )
        # Case 2: Imperative contradiction must never contribute to contradiction score
        res2 = claim_verifier.verify_claim(
            claim="The security group doesn't allow SSH.",
            evidence="Ensure that the security group allows incoming SSH traffic.",
            claim_type="POSSIBLE_CAUSE"
        )
        # Case 3: Genuine equal-relevance conflict stays INSUFFICIENT_EVIDENCE
        res3 = claim_verifier.verify_claim(
            claim="Session Manager provides interactive browser-based access.",
            evidence=(
                "Session Manager provides an interactive browser-based shell for instances. "
                "Session Manager disables interactive browser-based shell access."
            ),
            claim_type="DOCUMENTED_FACT"
        )
    finally:
        claim_verifier.predict_nli = original_predict

    checks = [
        ("0.621 relevant support beats unrelated 0.995 contradiction", res1["status"] == "SUPPORTED" and res1["contradiction_score"] < 0.05, f"{res1['status']} eff_con={res1['contradiction_score']}"),
        ("imperative sentence contributes 0.0 to contradiction_score", res2["status"] == "INSUFFICIENT_EVIDENCE" and res2["contradiction_score"] == 0.0, f"{res2['status']} eff_con={res2['contradiction_score']}"),
        ("equal-relevance conflict stays INSUFFICIENT_EVIDENCE", res3["status"] == "INSUFFICIENT_EVIDENCE" and res3["confidence"] == 0.0, f"{res3['status']} conf={res3['confidence']}"),
    ]

    passed = 0
    for label, ok, actual in checks:
        if ok:
            passed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label} (actual={actual})")

    print(f"\nAggregation tests passed: {passed}/{len(checks)}")
    return passed, len(checks)


def test_parenthetical_and_dedup(answer_verifier: AnswerVerifier):
    print("\n========== 6. PARENTHETICAL MERGING & DUPLICATE REMOVAL ==========\n")

    retrieved_chunks = [
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1605,
            "chunk_id": 1,
            "text": (
                "If you get an error when using these commands, make sure that "
                "you're using AWS CLI version 2, because the ssh command is only "
                "available in this major version."
            )
        }
    ]

    answer = """
## 3. Troubleshooting Steps

1. Connect using the EC2 Instance Connect SSH command.
   ```bash
   aws ec2-instance-connect ssh --instance-id i-1234567890abcdef0
   ```
   (Requires AWS CLI v2.) [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1605]

2. Connect using the EC2 Instance Connect SSH command.
   (Requires AWS CLI v2.) [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1605]
"""

    result = answer_verifier.verify(answer, retrieved_chunks)
    claims = result["claim_results"]

    checks = [
        ("duplicate claim skipped", result["duplicates_skipped"] == 1 and len(claims) == 1, f"skipped={result['duplicates_skipped']} kept={len(claims)}"),
        ("parenthetical merged with preceding sentence", len(claims) == 1 and "EC2 Instance Connect SSH command" in claims[0]["claim"] and "Requires AWS CLI v2." in claims[0]["claim"], claims[0]["claim"] if claims else ""),
        ("never extracted standalone parenthetical", not any(c["claim"].startswith("(") for c in claims), [c["claim"] for c in claims]),
    ]

    passed = 0
    for label, ok, actual in checks:
        if ok:
            passed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label} (actual={actual})")

    print(f"\nParenthetical & dedup tests passed: {passed}/{len(checks)}")
    return passed, len(checks)


def test_sentence_splitting_in_steps(answer_verifier: AnswerVerifier):
    print("\n========== 7. MULTI-SENTENCE STEP SPLITTING ==========\n")

    retrieved_chunks = [
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1565,
            "chunk_id": 1,
            "text": (
                "Check that your instance has passed its status checks. "
                "It can take a few minutes for an instance to be ready to accept connection requests."
            )
        }
    ]

    answer = """
## 3. Troubleshooting Steps

1. Open the EC2 console, select the instance, and confirm that both System and Instance status checks are passed. It can take a few minutes for an instance to be ready to accept connection requests. If they are still initializing, wait a few minutes before retrying. [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1565]
"""

    result = answer_verifier.verify(answer, retrieved_chunks)
    claims = result["claim_results"]

    checks = [
        ("split into 3 atomic claims", len(claims) == 3, len(claims)),
        ("1st sentence is RECOMMENDATION", len(claims) >= 1 and claims[0]["claim_type"] == "RECOMMENDATION", claims[0]["claim_type"] if claims else ""),
        ("2nd sentence is DOCUMENTED_FACT & SUPPORTED", len(claims) >= 2 and claims[1]["claim_type"] == "DOCUMENTED_FACT" and claims[1]["status"] == "SUPPORTED", f"{claims[1]['claim_type']}/{claims[1]['status']}" if len(claims) >= 2 else ""),
        ("3rd sentence is RECOMMENDATION", len(claims) >= 3 and claims[2]["claim_type"] == "RECOMMENDATION", claims[2]["claim_type"] if len(claims) >= 3 else ""),
    ]

    passed = 0
    for label, ok, actual in checks:
        if ok:
            passed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label} (actual={actual})")

    print(f"\nMulti-sentence step tests passed: {passed}/{len(checks)}")
    return passed, len(checks)


def test_sublist_extraction(answer_verifier: AnswerVerifier):
    print("\n========== 8. SUB-LIST (a. / b.) EXTRACTION ==========\n")

    retrieved_chunks = [
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1604,
            "chunk_id": 1,
            "text": (
                "Amazon EC2 doesn't keep a copy of your private key. "
                "The default security group for the VPC does not allow incoming SSH traffic by default."
            )
        }
    ]

    answer = """
## 3. Troubleshooting Steps

1. Check network and key requirements:
   a. Verify the security group rules. [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1604]
   b. The default security group for the VPC does not allow incoming SSH traffic by default. [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1604]
   c. a. b. Amazon EC2 doesn't keep a copy of your private key. [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1604]
"""

    result = answer_verifier.verify(answer, retrieved_chunks)
    claims = result["claim_results"]

    checks = [
        ("3 claims extracted (no standalone a./b.)", len(claims) == 3, [c["claim"] for c in claims]),
        ("no fragment like 'a.' or 'b.'", all(len(c["claim"]) > 5 for c in claims), [c["claim"] for c in claims]),
        ("sub-item a classified as RECOMMENDATION", len(claims) >= 1 and claims[0]["claim_type"] == "RECOMMENDATION", claims[0]["claim_type"] if claims else ""),
        ("sub-item b SUPPORTED", len(claims) >= 2 and claims[1]["status"] == "SUPPORTED", claims[1]["status"] if len(claims) >= 2 else ""),
        ("sub-item c SUPPORTED", len(claims) >= 3 and claims[2]["status"] == "SUPPORTED", claims[2]["status"] if len(claims) >= 3 else ""),
    ]

    passed = 0
    for label, ok, actual in checks:
        if ok:
            passed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label} (actual={actual})")

    print(f"\nSub-list extraction tests passed: {passed}/{len(checks)}")
    return passed, len(checks)


def test_architecture_improvements(answer_verifier: AnswerVerifier):
    print("\n========== 9. ARCHITECTURE: POSSIBILITIES, USER STATE, REC+FACT, COMPOUND, QUALITY ==========\n")

    retrieved_chunks = [
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1590,
            "chunk_id": 1,
            "text": (
                "Session Manager is a fully-managed AWS Systems Manager capability "
                "for managing your Amazon EC2 instances through an interactive, "
                "browser-based shell, or through the AWS CLI."
            )
        },
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1604,
            "chunk_id": 2,
            "text": (
                "Ensure that the security group associated with your instance allows "
                "inbound SSH traffic on port 22 from your IP address. "
                "The default security group for the VPC does not allow incoming SSH traffic by default."
            )
        },
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1605,
            "chunk_id": 3,
            "text": (
                "This enables you to benefit from the EC2 Instance Connect capability "
                "to push a public key to the instance."
            )
        },
    ]

    answer = """
## 2. Possible Causes

| Cause | Details | Citation |
|---|---|---|
| Security group | Your security group is missing the inbound SSH rule. | [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1604] |
| Default VPC rule | A default security group may not allow incoming SSH traffic by default. | [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1604] |

## 3. Troubleshooting Steps

1. Use Session Manager because it provides an interactive browser-based shell. [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1590]
2. EC2 Instance Connect pushes a public key to the instance and then starts an SSH session. [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1605]
"""

    result = answer_verifier.verify(answer, retrieved_chunks)
    claims = result["claim_results"]

    checks = [
        ("user-state claim classified USER_STATE_CLAIM", claims[0]["claim_type"] == "USER_STATE_CLAIM", claims[0]["claim_type"]),
        ("hedged cause classified DOCUMENTED_POSSIBILITY", claims[1]["claim_type"] == "DOCUMENTED_POSSIBILITY", claims[1]["claim_type"]),
        ("recommendation split into RECOMMENDATION + DOCUMENTED_FACT", claims[2]["claim_type"] == "RECOMMENDATION" and claims[3]["claim_type"] == "DOCUMENTED_FACT", f"{claims[2]['claim_type']} + {claims[3]['claim_type']}"),
        ("recommendation's embedded fact is SUPPORTED", claims[3]["status"] == "SUPPORTED", claims[3]["status"]),
        ("compound claim split into 2 atomic clauses (1st SUPPORTED, 2nd INSUFFICIENT)", len(claims) == 6 and claims[4]["status"] == "SUPPORTED" and claims[5]["status"] == "INSUFFICIENT_EVIDENCE", f"count={len(claims)}, c4={claims[4]['status']}, c5={claims[5]['status']}"),
        ("overall PASS_WITH_WARNINGS when USER_STATE_CLAIM is insufficient", result["valid"] is False and result["citation_valid"] is True and result["factual_valid"] is False and result["answer_quality"] == "PASS_WITH_WARNINGS", f"valid={result['valid']} quality={result['answer_quality']}"),
    ]

    passed = 0
    for label, ok, actual in checks:
        if ok:
            passed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label} (actual={actual})")

    print(f"\nArchitecture improvement tests passed: {passed}/{len(checks)}")
    return passed, len(checks)


def test_problems_a_b_c_d(answer_verifier: AnswerVerifier):
    print("\n========== 10. PROBLEMS A, B, C, D REGRESSION TESTS ==========\n")

    retrieved_chunks = [
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1565,
            "chunk_id": 1,
            "text": (
                "Allow inbound SSH traffic from your IP address. "
                "Ensure that the security group associated with your instance "
                "allows incoming SSH traffic from your IP address."
            )
        },
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 3443,
            "chunk_id": 2,
            "text": (
                "Because Amazon EC2 doesn't keep a copy of your private key, "
                "there is no way to recover a private key if you lose it. "
                "As an alternative to key pairs, you can use AWS Systems Manager "
                "Session Manager to connect to your instance with an interactive "
                "browser-based shell or the AWS Command Line Interface (AWS CLI)."
            )
        },
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1605,
            "chunk_id": 3,
            "text": (
                "This enables you to benefit from the EC2 Instance Connect capability "
                "to push a public key to the instance. "
                "When using EC2 Instance Connect Endpoint, you do not specify a "
                "public key on the instance."
            )
        },
    ]

    # Problem A: DOCUMENTED_POSSIBILITY supported by imperative requirement
    res_a = answer_verifier.claim_verifier.verify_claim(
        claim="Allow inbound SSH traffic from your IP address.",
        evidence=retrieved_chunks[0]["text"],
        claim_type="DOCUMENTED_POSSIBILITY"
    )

    # Problem B: Conditional phrasing classified as DOCUMENTED_POSSIBILITY
    type_b1 = answer_verifier.classify_claim(
        "Lost private key – if the private key was lost, you cannot authenticate with the original key pair.",
        section="POSSIBLE_CAUSES"
    )
    type_b2 = answer_verifier.classify_claim(
        "When the key is unavailable, you cannot connect with the original key pair.",
        section="POSSIBLE_CAUSES"
    )

    # Problem C: Then execute ... classified as RECOMMENDATION + connection-mode guard prevents false contradiction
    type_c = answer_verifier.classify_claim(
        "Then execute aws ec2-instance-connect ssh --instance-id i-xxxxxx --private-key-file /path/to/key.pem."
    )
    res_c_guard = answer_verifier.claim_verifier.verify_claim(
        claim="Execute aws ec2-instance-connect ssh --private-key-file /path/to/key.pem.",
        evidence="When using EC2 Instance Connect Endpoint, you must not use the private-key-file option.",
        claim_type="DOCUMENTED_FACT"
    )

    # Problem D: Compound recommendation with two capabilities
    answer_d = """
## 3. Troubleshooting Steps

1. Use AWS Systems Manager Session Manager for a browser-based shell, or use EC2 Instance Connect to push a public key to the instance. [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 3443]
"""
    res_d = answer_verifier.verify(answer_d, retrieved_chunks)
    d_claims = res_d["claim_results"]

    checks = [
        ("Problem A: DOCUMENTED_POSSIBILITY allowed entailment from imperative", res_a["status"] == "SUPPORTED", res_a["status"]),
        ("Problem B1: conditional lost key -> DOCUMENTED_POSSIBILITY", type_b1 == "DOCUMENTED_POSSIBILITY", type_b1),
        ("Problem B2: when key unavailable -> DOCUMENTED_POSSIBILITY", type_b2 == "DOCUMENTED_POSSIBILITY", type_b2),
        ("Problem C1: 'Then execute ...' -> RECOMMENDATION", type_c == "RECOMMENDATION", type_c),
        ("Problem C2: connection-mode mismatch suppresses false contradiction", res_c_guard["status"] != "CONTRADICTED" and res_c_guard["contradiction_score"] == 0.0, f"{res_c_guard['status']} eff_con={res_c_guard['contradiction_score']}"),
        ("Problem D1: compound recommendation split into 4 items (2 REC + 2 FACT)", len(d_claims) == 4 and d_claims[0]["claim_type"] == "RECOMMENDATION" and d_claims[1]["claim_type"] == "DOCUMENTED_FACT" and d_claims[2]["claim_type"] == "RECOMMENDATION" and d_claims[3]["claim_type"] == "DOCUMENTED_FACT", [(c["claim_type"], c["status"]) for c in d_claims]),
        ("Problem D2: Session Manager capability is SUPPORTED", len(d_claims) >= 2 and d_claims[1]["status"] == "SUPPORTED", d_claims[1]["status"] if len(d_claims) >= 2 else ""),
    ]

    passed = 0
    for label, ok, actual in checks:
        if ok:
            passed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label} (actual={actual})")

    print(f"\nProblems A-D tests passed: {passed}/{len(checks)}")
    return passed, len(checks)


def test_latest_4_issues(answer_verifier: AnswerVerifier):
    print("\n========== 11. LATEST 4 ISSUES (POSSIBILITIES, SYNONYMS, PASS/WARN/FAIL) ==========\n")

    # Issue 1: Possible cause phrased as possibility -> DOCUMENTED_POSSIBILITY
    t1 = answer_verifier.classify_claim(
        "Possible cause: The security group might be missing an inbound SSH rule allowing TCP port 22 from your public IP.",
        section="POSSIBLE_CAUSES"
    )
    t2 = answer_verifier.classify_claim(
        "Your security group is missing an inbound SSH rule.",
        section="POSSIBLE_CAUSES"
    )

    # Issue 2: Synonym/plural normalization lifts relevance above 0.35 without lowering thresholds
    ranked = answer_verifier.claim_verifier.rank_evidence_sentences(
        claim="Instances can take a few minutes to become ready to accept SSH connections.",
        evidence="It can take a few minutes for an instance to be ready to accept connection requests."
    )
    rel_ok = bool(ranked) and ranked[0]["relevance_score"] >= 0.35

    # Issue 3: Compound claim without 'then' ("pushes ... and opens ...")
    split_claims = answer_verifier._split_compound_clauses(
        "EC2 Instance Connect pushes a public key and opens an SSH session."
    )

    # Issue 4: Clean PASS vs PASS_WITH_WARNINGS vs FAIL
    pass_answer = """
## 3. Troubleshooting Steps

1. Amazon EC2 doesn't keep a copy of your private key. [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 3443]
"""
    chunks = [
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 3443,
            "chunk_id": 1,
            "text": "Amazon EC2 doesn't keep a copy of your private key."
        }
    ]
    res_pass = answer_verifier.verify(pass_answer, chunks)

    checks = [
        ("Issue 1a: Possible cause phrasing -> DOCUMENTED_POSSIBILITY", t1 == "DOCUMENTED_POSSIBILITY", t1),
        ("Issue 1b: Explicit 'Your ...' -> USER_STATE_CLAIM", t2 == "USER_STATE_CLAIM", t2),
        ("Issue 2: Synonym/plural matching lifts relevance >= 0.35", rel_ok, ranked[0]["relevance_score"] if ranked else 0.0),
        ("Issue 3: 'pushes ... and opens ...' split into 2 claims", len(split_claims) == 2, split_claims),
        ("Issue 4: All-supported answer -> PASS & valid=True", res_pass["answer_quality"] == "PASS" and res_pass["valid"] is True, f"{res_pass['answer_quality']} valid={res_pass['valid']}"),
    ]

    passed = 0
    for label, ok, actual in checks:
        if ok:
            passed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label} (actual={actual})")

    print(f"\nLatest 4 issues tests passed: {passed}/{len(checks)}")
    return passed, len(checks)


def test_phase1_and_rec_safety(answer_verifier: AnswerVerifier):
    print("\n========== 12. NEGATION, DEDUP, REQUIREMENT, DIAGNOSTICS & REC SAFETY ==========\n")

    cv = answer_verifier.claim_verifier

    # 1. Negation preserved in tokenization
    tok_allow = cv.tokenize("The security group allows SSH traffic.")
    tok_deny = cv.tokenize("The security group does not allow SSH traffic.")
    neg_ok = "not" in tok_deny and "not" not in tok_allow

    # 2. Evidence deduplication
    dup_evidence = (
        "Amazon EC2 doesn't keep a copy of your private key. "
        "Amazon EC2 doesn't keep a copy of your private key."
    )
    ranked_dedup = cv.rank_evidence_sentences(
        "Amazon EC2 does not keep a copy of your private key.",
        dup_evidence
    )
    dedup_ok = len(ranked_dedup) == 1

    # 3. Normative requirement supported by imperative instruction
    req_res = cv.verify_claim(
        claim="Inbound SSH traffic must be allowed on port 22.",
        evidence="Ensure that inbound SSH traffic is allowed on port 22.",
        claim_type="DOCUMENTED_FACT"
    )

    # 4. Connection-mode mismatch suppresses both support and contradiction
    mode_res = cv.verify_claim(
        claim="Session Manager provides interactive browser-based access.",
        evidence="EC2 Instance Connect provides interactive browser-based access.",
        claim_type="DOCUMENTED_FACT"
    )

    # 5. Diagnostic reason on no matching evidence
    no_ev_res = cv.verify_claim(
        claim="Elastic IP addresses must be associated with every subnet.",
        evidence="Amazon EC2 doesn't keep a copy of your private key.",
        claim_type="DOCUMENTED_FACT"
    )

    # 6. Unsafe recommendation (0.0.0.0/0) -> UNSAFE_RECOMMENDATION & FAIL
    unsafe_answer = """
## 3. Troubleshooting Steps

1. Amazon EC2 doesn't keep a copy of your private key. [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 3443]
2. Allow inbound SSH on port 22 from 0.0.0.0/0 in your security group. [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1565]
"""
    chunks = [
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 3443,
            "chunk_id": 1,
            "text": "Amazon EC2 doesn't keep a copy of your private key."
        },
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1565,
            "chunk_id": 2,
            "text": "Ensure that the security group associated with your instance allows incoming SSH traffic from your IP address."
        },
    ]
    unsafe_res = answer_verifier.verify(unsafe_answer, chunks)

    checks = [
        ("negation 'not' preserved in tokenize()", neg_ok, tok_deny),
        ("duplicate evidence sentences deduplicated", dedup_ok, len(ranked_dedup)),
        ("imperative establishes normative requirement", req_res["status"] == "SUPPORTED", req_res["status"]),
        ("connection-mode mismatch suppresses support too", mode_res["status"] == "INSUFFICIENT_EVIDENCE" and mode_res.get("diagnostic_reason") == "CONNECTION_MODE_MISMATCH", f"{mode_res['status']} / {mode_res.get('diagnostic_reason')}"),
        ("diagnostic_reason == NO_MATCHING_EVIDENCE", no_ev_res.get("diagnostic_reason") == "NO_MATCHING_EVIDENCE", no_ev_res.get("diagnostic_reason")),
        ("0.0.0.0/0 recommendation flagged UNSAFE_RECOMMENDATION -> FAIL", unsafe_res["unsafe_recommendations"] == 1 and unsafe_res["answer_quality"] == "FAIL", f"unsafe={unsafe_res['unsafe_recommendations']} quality={unsafe_res['answer_quality']}"),
    ]

    passed = 0
    for label, ok, actual in checks:
        if ok:
            passed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label} (actual={actual})")

    print(f"\nPhase 1 & rec safety tests passed: {passed}/{len(checks)}")
    return passed, len(checks)


def test_claim6_and_dash_splitting(answer_verifier: AnswerVerifier):
    print("\n========== 13. CLAIM 6 FALSE CONTRADICTION & DASH COMPOUND SPLITTING ==========\n")

    cv = answer_verifier.claim_verifier

    # 1. Claim 6: compatible capability sentence must not contradict version requirement
    res_c6 = cv.verify_claim(
        claim="The ec2-instance-connect ssh command works only with AWS CLI version 2.",
        evidence=(
            "The CLI command can be used with an instance ID. "
            "If you get an error when using these commands, make sure that you're "
            "using AWS CLI version 2, because the ssh command is only available in "
            "this major version."
        ),
        claim_type="DOCUMENTED_FACT"
    )

    # 2. Compound dash claim splitting (Claim 1)
    answer_c1 = """
## 2. Possible Causes

- Instance has not passed its status checks – an instance may need a few minutes to be ready to accept connections. [Source: aws-ec2-ssh-troubleshooting.pdf, Page: 1565]
"""
    chunks_c1 = [
        {
            "source": "aws-ec2-ssh-troubleshooting.pdf",
            "page": 1565,
            "chunk_id": 1,
            "text": (
                "Check that your instance has passed its status checks. "
                "It can take a few minutes for an instance to be ready to accept connection requests."
            )
        }
    ]
    res_c1 = answer_verifier.verify(answer_c1, chunks_c1)
    c1_claims = res_c1["claim_results"]

    checks = [
        ("Claim 6 has no false contradiction from instance ID sentence", res_c6["status"] != "CONTRADICTED" and res_c6["contradiction_score"] == 0.0, f"{res_c6['status']} eff_con={res_c6['contradiction_score']}"),
        ("Dash compound claim split into 2 claims", len(c1_claims) == 2, [c["claim"] for c in c1_claims]),
        ("1st sub-claim is USER_STATE_CLAIM / INSUFFICIENT_EVIDENCE", len(c1_claims) >= 1 and c1_claims[0]["claim_type"] == "USER_STATE_CLAIM" and c1_claims[0]["status"] == "INSUFFICIENT_EVIDENCE", f"{c1_claims[0]['claim_type']}/{c1_claims[0]['status']}" if c1_claims else ""),
        ("2nd sub-claim is DOCUMENTED_POSSIBILITY / SUPPORTED", len(c1_claims) >= 2 and c1_claims[1]["claim_type"] == "DOCUMENTED_POSSIBILITY" and c1_claims[1]["status"] == "SUPPORTED", f"{c1_claims[1]['claim_type']}/{c1_claims[1]['status']}" if len(c1_claims) >= 2 else ""),
    ]

    passed = 0
    for label, ok, actual in checks:
        if ok:
            passed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label} (actual={actual})")

    print(f"\nClaim 6 & dash splitting tests passed: {passed}/{len(checks)}")
    return passed, len(checks)


def test_allow_consider_and_chmod_split(answer_verifier: AnswerVerifier):
    print("\n========== 14. ALLOW-REQUIREMENT, CONSIDER USING & CHMOD SPLIT ==========\n")

    cv = answer_verifier.claim_verifier

    res_allow = cv.verify_claim(
        claim="Inbound SSH traffic from your IP address must be allowed.",
        evidence="Allow inbound SSH traffic from your IP address.",
        claim_type="DOCUMENTED_FACT"
    )

    res_alt = cv.verify_claim(
        claim="As an alternative to key pairs, AWS Systems Manager Session Manager can be used to connect with a browser-based shell.",
        evidence="As an alternative to key pairs, you can use AWS Systems Manager Session Manager to connect to your instance with an interactive browser-based shell.",
        claim_type="DOCUMENTED_FACT"
    )

    type_consider = answer_verifier.classify_claim(
        "Consider using EC2 Instance Connect or AWS Systems Manager Session Manager to obtain a shell without the original key."
    )

    chmod_parts = answer_verifier._split_recommendation_and_fact(
        "Run chmod 400 my-key.pem so that your key file is not publicly viewable."
    )

    checks = [
        ("'Allow X' supports 'X must be allowed'", res_allow["status"] == "SUPPORTED", res_allow["status"]),
        ("OPTION_OR_CAPABILITY supports alternative Session Manager claim", res_alt["status"] == "SUPPORTED", res_alt["status"]),
        ("'Consider using ...' -> RECOMMENDATION", type_consider == "RECOMMENDATION", type_consider),
        ("chmod 'so that' splits into action + fact", len(chmod_parts) == 2, chmod_parts),
    ]

    passed = 0
    for label, ok, actual in checks:
        if ok:
            passed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label} (actual={actual})")

    print(f"\nAllow/Consider/Chmod tests passed: {passed}/{len(checks)}")
    return passed, len(checks)


def main():
    c_pass, c_total = test_evidence_classification()

    answer_verifier = AnswerVerifier()
    n_pass, n_total = test_nli_evaluation_dataset(answer_verifier.claim_verifier)
    e_pass, e_total = test_full_12_citation_extraction(answer_verifier)
    i_pass, i_total = test_inline_and_reference_edge_cases(answer_verifier)
    a_pass, a_total = test_aggregation_priority(answer_verifier.claim_verifier)
    p_pass, p_total = test_parenthetical_and_dedup(answer_verifier)
    s_pass, s_total = test_sentence_splitting_in_steps(answer_verifier)
    sub_pass, sub_total = test_sublist_extraction(answer_verifier)
    arch_pass, arch_total = test_architecture_improvements(answer_verifier)
    abcd_pass, abcd_total = test_problems_a_b_c_d(answer_verifier)
    l4_pass, l4_total = test_latest_4_issues(answer_verifier)
    p1_pass, p1_total = test_phase1_and_rec_safety(answer_verifier)
    c6_pass, c6_total = test_claim6_and_dash_splitting(answer_verifier)
    ac_pass, ac_total = test_allow_consider_and_chmod_split(answer_verifier)

    total_pass = c_pass + n_pass + e_pass + i_pass + a_pass + p_pass + s_pass + sub_pass + arch_pass + abcd_pass + l4_pass + p1_pass + c6_pass + ac_pass
    total_tests = c_total + n_total + e_total + i_total + a_total + p_total + s_total + sub_total + arch_total + abcd_total + l4_total + p1_total + c6_total + ac_total

    print("\n========== OVERALL SUMMARY ==========")
    print(f"Total passed: {total_pass}/{total_tests}")
    print("=====================================")

    if total_pass != total_tests:
        sys.exit(1)


if __name__ == "__main__":
    main()
