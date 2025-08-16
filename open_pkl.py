import pickle

with open("demos1.pkl", "rb") as f:
    data = pickle.load(f)

print("Keys:", data.keys())
print("总条数:", len(data["observations"]))

# 看第一个 observation
print("第一个 observation 类型:", type(data["observations"][0]))
print("第一个 observation 值:", data["observations"][0])

# 如果 observation 是 dict
if isinstance(data["observations"][0], dict):
    print("obs keys:", data["observations"][0].keys())
    print("img 形状:", data["observations"][0]["img"].shape)
    print("depth 形状:", data["observations"][0]["depth"].shape)

# 看第一个 action
print("第一个 action 类型:", type(data["actions"][0]))
print("第一个 action 值:", data["actions"][0])
