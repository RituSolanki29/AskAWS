import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.verification.claim_verifier import ClaimVerifier
from app.verification.answer_verifier import AnswerVerifier


EVAL_DATASET = [
    # --- SUPPORTED ---
    {
        "claim": "Amazon EC2 does not keep a copy of your private key.",
        "evidence": "Amazon EC2 doesn't keep a copy of your private key. There is no way to recover a private key if you lose it.",
        "claim_type": "DOCUMENTED_FACT",
        "label": "SUPPORTED",
    },
    {
        "claim": "The EC2 security group must allow inbound SSH traffic on TCP port 22.",
        "evidence": "The security group attached to an EC2 instance must allow inbound SSH traffic on TCP port 22 from the client's IP address.",
        "claim_type": "DOCUMENTED_FACT",
        "label": "SUPPORTED",
    },
    {
        "claim": "Session Manager provides interactive browser-based shell access.",
        "evidence": "Session Manager is a fully-managed AWS Systems Manager capability for managing your Amazon EC2 instances through an interactive, browser-based shell, or through the AWS CLI.",
        "claim_type": "DOCUMENTED_FACT",
        "label": "SUPPORTED",
    },
    {
        "claim": "The ssh command is only available in AWS CLI version 2.",
        "evidence": "If you get an error when using these commands, make sure that you're using AWS CLI version 2, because the ssh command is only available in this major version.",
        "claim_type": "DOCUMENTED_FACT",
        "label": "SUPPORTED",
    },
    {
        "claim": "EC2 Instance Connect pushes a public key to the instance.",
        "evidence": "This enables you to benefit from the EC2 Instance Connect capability to push a public key to the instance.",
        "claim_type": "DOCUMENTED_FACT",
        "label": "SUPPORTED",
    },
    {
        "claim": "If the SSH command is not recognized on your computer, install an SSH client.",
        "evidence": "If your computer doesn't recognize the command, you must install an SSH client.",
        "claim_type": "DOCUMENTED_FACT",
        "label": "SUPPORTED",
    },
    # --- CONTRADICTED ---
    {
        "claim": "Amazon EC2 stores a copy of every user's private key.",
        "evidence": "Amazon EC2 doesn't keep a copy of your private key.",
        "claim_type": "DOCUMENTED_FACT",
        "label": "CONTRADICTED",
    },
    {
        "claim": "You can easily recover a lost EC2 private key from AWS.",
        "evidence": "Amazon EC2 doesn't keep a copy of your private key. There is no way to recover a private key if you lose it.",
        "claim_type": "DOCUMENTED_FACT",
        "label": "CONTRADICTED",
    },
    {
        "claim": "The EC2 security group must allow inbound SSH traffic on TCP port 443.",
        "evidence": "The security group attached to an EC2 instance must allow inbound SSH traffic on TCP port 22 from the client's IP address.",
        "claim_type": "DOCUMENTED_FACT",
        "label": "CONTRADICTED",
    },
    # --- INSUFFICIENT_EVIDENCE ---
    {
        "claim": "The security group attached to the instance does not allow inbound SSH traffic.",
        "evidence": "Ensure that the security group associated with your instance allows incoming SSH traffic from your IP address.",
        "claim_type": "POSSIBLE_CAUSE",
        "label": "INSUFFICIENT_EVIDENCE",
    },
    {
        "claim": "The instance has not passed its status checks.",
        "evidence": "Check that your instance has passed its status checks.",
        "claim_type": "POSSIBLE_CAUSE",
        "label": "INSUFFICIENT_EVIDENCE",
    },
    {
        "claim": "Your local computer does not have an SSH client installed.",
        "evidence": "Your local computer might have an SSH client installed by default.",
        "claim_type": "POSSIBLE_CAUSE",
        "label": "INSUFFICIENT_EVIDENCE",
    },
    {
        "claim": "Connecting to a private IP from outside the VPC will fail.",
        "evidence": "Use the instance's public IPv4 address or public DNS name to connect over the internet.",
        "claim_type": "DOCUMENTED_FACT",
        "label": "INSUFFICIENT_EVIDENCE",
    },
    {
        "claim": "Every EC2 instance must have an Elastic IP address to use SSH.",
        "evidence": "The security group attached to an EC2 instance must allow inbound SSH traffic on TCP port 22 from the client's IP address.",
        "claim_type": "DOCUMENTED_FACT",
        "label": "INSUFFICIENT_EVIDENCE",
    },
    # --- RECOMMENDATION (handled by AnswerVerifier.classify_claim) ---
    {
        "claim": "Verify that your security group allows inbound SSH traffic on port 22.",
        "evidence": "Ensure that the security group associated with your instance allows incoming SSH traffic from your IP address.",
        "claim_type": "RECOMMENDATION",
        "label": "NOT_FACT_CHECKED",
    },
    {
        "claim": "If they are still initializing, wait a few minutes before retrying.",
        "evidence": "Check that your instance has passed its status checks.",
        "claim_type": "RECOMMENDATION",
        "label": "NOT_FACT_CHECKED",
    },
]


def main():
    verifier = ClaimVerifier()
    labels = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE", "NOT_FACT_CHECKED"]
    tp = {lbl: 0 for lbl in labels}
    fp = {lbl: 0 for lbl in labels}
    fn = {lbl: 0 for lbl in labels}

    correct = 0
    print("\n========== VERIFIER EVALUATION DATASET ==========\n")

    for idx, item in enumerate(EVAL_DATASET, start=1):
        expected = item["label"]
        if item["claim_type"] == "RECOMMENDATION":
            detected_type = AnswerVerifier.classify_claim(item["claim"])
            actual = "NOT_FACT_CHECKED" if detected_type == "RECOMMENDATION" else "DOCUMENTED_FACT"
        else:
            res = verifier.verify_claim(
                claim=item["claim"],
                evidence=item["evidence"],
                claim_type=item["claim_type"],
            )
            actual = res["status"]

        if actual == expected:
            correct += 1
            tp[expected] += 1
        else:
            fp[actual] = fp.get(actual, 0) + 1
            fn[expected] += 1

        print(f"[{ 'PASS' if actual == expected else 'FAIL' }] #{idx:2d} expected={expected:<21} actual={actual:<21} | {item['claim'][:65]}")

    print("\n========== METRICS ==========")
    for lbl in labels:
        prec = tp[lbl] / (tp[lbl] + fp[lbl]) if (tp[lbl] + fp[lbl]) > 0 else 0.0
        rec = tp[lbl] / (tp[lbl] + fn[lbl]) if (tp[lbl] + fn[lbl]) > 0 else 0.0
        print(f"{lbl:<22} precision={prec:.2f} recall={rec:.2f} (tp={tp[lbl]}, fp={fp[lbl]}, fn={fn[lbl]})")
    print(f"Overall accuracy: {correct}/{len(EVAL_DATASET)} ({correct / len(EVAL_DATASET):.1%})")
    print("=============================")

    if correct != len(EVAL_DATASET):
        sys.exit(1)


if __name__ == "__main__":
    main()
