#!/usr/bin/env python3
"""
approve_full_training.py
------------------------
Human-review approval gate for Beyond Sight full training.

This script manages the human_review_status.json file that the
train_full.py driver checks before launching full training.

Features:
  - Displays current approval status
  - Requires explicit --approve flag AND --reviewer-name to approve
  - Records: reviewer name, timestamp, reason
  - Never auto-approves
  - Supports --revoke to reset approval to pending

Usage:
    # View current status:
    python training/scripts/approve_full_training.py \\
        --status-file path/to/human_review_status.json

    # Approve full training:
    python training/scripts/approve_full_training.py \\
        --status-file path/to/human_review_status.json \\
        --approve \\
        --reviewer-name "John Doe" \\
        --reason "Smoke test passed, metrics acceptable"

    # Revoke approval:
    python training/scripts/approve_full_training.py \\
        --status-file path/to/human_review_status.json \\
        --revoke \\
        --reviewer-name "John Doe" \\
        --reason "Found issue in dataset"
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path


def load_status(status_file: Path) -> dict:
    """Load existing status file or return a default structure."""
    if status_file.exists():
        try:
            with open(status_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"[WARN] Could not read existing status file: {e}")
            print("       Creating a new status record.")

    return {
        "full_training_approved": False,
        "status": "pending",
        "reviewer_name": None,
        "approved_at": None,
        "revoked_at": None,
        "reason": None,
        "history": [],
    }


def save_status(status_file: Path, status: dict):
    """Save the status to the JSON file."""
    status_file.parent.mkdir(parents=True, exist_ok=True)
    with open(status_file, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)
    print(f"\n  Status saved to: {status_file}")


def display_status(status: dict):
    """Display the current approval status."""
    print("\n" + "=" * 60)
    print("  BEYOND SIGHT — FULL TRAINING APPROVAL STATUS")
    print("=" * 60)
    approved = status.get("full_training_approved", False)
    current_status = status.get("status", "unknown")
    reviewer = status.get("reviewer_name", "N/A")
    approved_at = status.get("approved_at", "N/A")
    revoked_at = status.get("revoked_at", "N/A")
    reason = status.get("reason", "N/A")

    status_icon = "✅ APPROVED" if approved else "❌ NOT APPROVED"

    print(f"\n  Approval:    {status_icon}")
    print(f"  Status:      {current_status}")
    print(f"  Reviewer:    {reviewer}")
    print(f"  Approved at: {approved_at}")
    if revoked_at and revoked_at != "N/A":
        print(f"  Revoked at:  {revoked_at}")
    print(f"  Reason:      {reason}")

    history = status.get("history", [])
    if history:
        print(f"\n  History ({len(history)} entries):")
        for i, entry in enumerate(history[-5:], 1):
            print(f"    {i}. [{entry.get('action', '?')}] "
                  f"by {entry.get('reviewer', '?')} "
                  f"at {entry.get('timestamp', '?')}")
            if entry.get("reason"):
                print(f"       Reason: {entry['reason']}")

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Beyond Sight — Human Review Approval Gate",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script manages the approval gate for full training.
Training CANNOT proceed unless full_training_approved is set to true.
Approval requires an explicit --approve flag and --reviewer-name.

Examples:
  # View status:
  python approve_full_training.py --status-file human_review_status.json

  # Approve:
  python approve_full_training.py --status-file human_review_status.json \\
      --approve --reviewer-name "Jane Smith" --reason "Smoke test passed"

  # Revoke:
  python approve_full_training.py --status-file human_review_status.json \\
      --revoke --reviewer-name "Jane Smith" --reason "Dataset issue found"
        """
    )
    parser.add_argument(
        "--status-file", required=True,
        help="Path to human_review_status.json"
    )
    parser.add_argument(
        "--approve", action="store_true",
        help="Approve full training (requires --reviewer-name)"
    )
    parser.add_argument(
        "--revoke", action="store_true",
        help="Revoke approval and reset to pending (requires --reviewer-name)"
    )
    parser.add_argument(
        "--reviewer-name", default=None,
        help="Name of the person approving or revoking (required for --approve and --revoke)"
    )
    parser.add_argument(
        "--reason", default=None,
        help="Reason for the approval or revocation"
    )
    args = parser.parse_args()

    if args.approve and args.revoke:
        print("[ERROR] Cannot specify both --approve and --revoke.")
        sys.exit(1)

    if (args.approve or args.revoke) and not args.reviewer_name:
        print("[ERROR] --reviewer-name is required when using --approve or --revoke.")
        sys.exit(1)

    status_file = Path(args.status_file)
    status = load_status(status_file)

    if args.approve:
        now = datetime.now().isoformat()
        # Record history
        status.setdefault("history", []).append({
            "action": "approved",
            "reviewer": args.reviewer_name,
            "timestamp": now,
            "reason": args.reason,
        })
        status["full_training_approved"] = True
        status["status"] = "approved"
        status["reviewer_name"] = args.reviewer_name
        status["approved_at"] = now
        status["revoked_at"] = None
        status["reason"] = args.reason

        display_status(status)
        save_status(status_file, status)
        print("  Full training has been APPROVED.")

    elif args.revoke:
        now = datetime.now().isoformat()
        # Record history
        status.setdefault("history", []).append({
            "action": "revoked",
            "reviewer": args.reviewer_name,
            "timestamp": now,
            "reason": args.reason,
        })
        status["full_training_approved"] = False
        status["status"] = "pending"
        status["reviewer_name"] = args.reviewer_name
        status["revoked_at"] = now
        status["reason"] = args.reason

        display_status(status)
        save_status(status_file, status)
        print("  Approval has been REVOKED. Status reset to pending.")

    else:
        # Just display current status
        display_status(status)
        if not status.get("full_training_approved", False):
            print("\n  To approve full training, run:")
            print(f"    python {__file__} --status-file {args.status_file} "
                  f"--approve --reviewer-name \"<your name>\" --reason \"<reason>\"")


if __name__ == "__main__":
    main()
