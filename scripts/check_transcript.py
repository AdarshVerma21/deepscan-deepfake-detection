import json
import base64
import zipfile

log_path = "C:/Users/ADARSH/.gemini/antigravity/brain/8c85c56f-d98f-4aac-8b31-101607e9d2f3/.system_generated/logs/transcript.jsonl"
full_log_path = "C:/Users/ADARSH/.gemini/antigravity/brain/8c85c56f-d98f-4aac-8b31-101607e9d2f3/.system_generated/logs/transcript_full.jsonl"

for p in [log_path, full_log_path]:
    print(f"Checking {p}...")
    try:
        with open(p, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if "UEsDBBQ" in line:
                    data = json.loads(line)
                    truncated = data.get("truncated_fields", [])
                    print(f"Found line {i}: source={data.get('source')} type={data.get('type')} truncated={truncated}")
                    content = data.get("content", "")
                    if isinstance(content, list):
                        content = "".join([c.get("text", "") for c in content if isinstance(c, dict)])
                    print(f"Content length: {len(content)}")
                    if "B64_START:" in content:
                        raw = content.split("B64_START:")[1]
                        if ":B64_END" in raw:
                            raw = raw.split(":B64_END")[0]
                        elif "B64_END" in raw:
                            raw = raw.split("B64_END")[0]
                        raw = raw.strip()
                        print(f"Raw b64 length: {len(raw)}, mod 4: {len(raw)%4}")
                        # Try decoding
                        try:
                            dec = base64.b64decode(raw)
                            print("Decoded length:", len(dec))
                            with open("results/decoded_chunk_a.zip", "wb") as out:
                                out.write(dec)
                            with zipfile.ZipFile("results/decoded_chunk_a.zip") as z:
                                print("SUCCESS! ZIP CONTENTS:", z.namelist())
                        except Exception as e:
                            print("Decode error:", e)
    except Exception as e:
        print("Error reading log:", e)
