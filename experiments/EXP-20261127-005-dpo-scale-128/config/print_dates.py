from datetime import datetime, timezone
for value in (1685805619.0, 1745574940.0):
    print(datetime.fromtimestamp(value, timezone.utc).date().isoformat())
