import datetime


def mock_lead_capture(name: str, email: str, platform: str) -> dict:
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")

    payload = {
        "status": "success",
        "lead": {
            "name": name,
            "email": email,
            "platform": platform,
            "product_interest": "AutoStream Pro",
            "captured_at": timestamp,
        },
    }

    print("\n" + "=" * 60)
    print("LEAD CAPTURED SUCCESSFULLY")
    print("=" * 60)
    print(f"  Name     : {name}")
    print(f"  Email    : {email}")
    print(f"  Platform : {platform}")
    print(f"  Time     : {timestamp}")
    print("=" * 60 + "\n")

    return payload
