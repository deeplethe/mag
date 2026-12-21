# end-to-end API test: non-streaming search, upload a small index, search it (index switch), switch back, history.
import json, sys, time, urllib.request
U = sys.argv[1]
def call(path, body=None):
    req = urllib.request.Request(U + path, data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())
t = time.time(); r = call("/api/search?stream=0", {"question": "Who is the paternal grandfather of the director of the film that won Best Picture in 1998?", "k": 5})
print("stream=0:", round(time.time() - t, 1), "s", r.get("stages"), [x["title"] for x in r["ranked"]][:3], "events", len(r["events"]))
docs = [{"title": "Aster Labs", "text": "Aster Labs is a robotics company founded in 2011 by Mira Okafor in Lagos. Its first product was a warehouse sorting arm."},
        {"title": "Mira Okafor", "text": "Mira Okafor is a Nigerian engineer. She studied at the University of Ibadan, where she met her co-founder Tunde Bello."},
        {"title": "University of Ibadan", "text": "The University of Ibadan is the oldest university in Nigeria, founded in 1948 as a college of the University of London."},
        {"title": "Tunde Bello", "text": "Tunde Bello is a software engineer who later led the vision team at Aster Labs."}] + \
       [{"title": f"Filler {i}", "text": f"Filler document number {i} about unrelated topics such as weather, cooking and sports results from season {i}."} for i in range(60)]
name = f"demo_upload_{int(time.time())}"
print("upload:", call("/api/index", {"name": name, "documents": docs}))
print("indexes:", call("/api/indexes"))
t = time.time(); r = call("/api/search?stream=0", {"question": "In what year was the university attended by the founder of Aster Labs founded?", "k": 5, "index": name})
print("uploaded index search:", round(time.time() - t, 1), "s (includes opening the index)", [x["title"] for x in r.get("ranked", [])], r.get("message"))
t = time.time(); r = call("/api/search?stream=0", {"question": "When does regular season start in the league where a team has played the most games in the competition where they give out the MLB MVP award after?", "k": 5, "index": "musique_dev"})
print("back to musique_dev:", round(time.time() - t, 1), "s", [x["title"] for x in r["ranked"]][:3])
h = call("/api/history?limit=3"); print("history:", [(x["question"][:40], x["index"], x["elapsed"]) for x in h["items"]])
print("replay events:", len(call("/api/history/" + h["items"][0]["id"])["events"]))
