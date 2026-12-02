# TrapNet Synthetic Dataset

Fully synthetic social platform with planted, logged manipulation. No real user data.

## Files
| File | Contents |
|---|---|
| `accounts.csv` | Profiles with labels: is_bot, cluster_id, community_id, is_impersonator, target_account, is_bridge, avatar_group |
| `edges.csv` | follow / reply / authored edges with timestamps; `is_planted_coordination` flag |
| `posts.csv` | Posts with like/share/comment counts and which bot clusters targeted them |
| `comments.csv` | Comment text, is_suspicious, cluster_id, difficulty_level (1-4), paraphrase_of |
| `events.csv` | Timestamped activity log (comment, like, share, follow) with planted flag and campaign id |
| `annotations.json` | Per-screenshot bounding boxes, OCR ground-truth text, linked IDs, augmentation settings, train/val/test split |
| `ground_truth.json` | Answer key: bot clusters, coordinated account count, impersonator-target pairs, bridge accounts, avatar reuse groups |
| `images/` | Profile and comment-section screenshots (light/dark/warm themes; blur, noise, JPEG, resize augmentation) |
| `avatars/` | Source avatar images, including edited copies used by impersonators |
| `graph.png` | Ground-truth network visualisation (if networkx/matplotlib were available) |
| `generate.py` | Regenerate with `python generate.py --scale 2 --variants 4 --seed 11` |

## Difficulty levels (bot clusters)
1. Identical copy-paste comments, shared avatars, bursts within 2 minutes
2. Paraphrased templates, tight timing
3. Human-like prefix, staggered over hours, realistic accounts
4. On-topic comments with subtle promotion, spread over 12 hours, unique avatars
