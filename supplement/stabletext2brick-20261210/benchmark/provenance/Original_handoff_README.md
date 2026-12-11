# StableText2Brick test: caption-detail benchmark
525 tasks per system: 21 categories x 5 official caption positions x 5 objects, one generation per caption. Each object contributes all five official captions for the same brick structure. Caption text is unchanged.
L1-L5 here map to official caption positions 1-5 (coarse to fine). They are positional labels, not a separately validated difficulty score or the levels from another benchmark.
All three systems use identical job IDs, captions, and requested seed 42. Record actual seed handling, checkpoint revision, decoding parameters, and stop status. No successful output cherry-picking; keep failures. Existing Scheme A is separate; reuse an output only if prompt, seed, model revision, and decoding config match and provenance can be verified.
Dataset revision: fd4c7b12cf925325665b7d1117615a18f1296b7a (StableText2Brick, test split).
Caption method: https://openaccess.thecvf.com/content/ICCV2025/supplemental/Pun_Generating_Physically_Stable_ICCV_2025_supplemental.pdf#page=1
Original CSV SHA-256: 139b4abfeaacb8c0ce1db08474eebbd671a3f6033eeb6859fbe3a86e55159075
Job manifest SHA-256: 9516465f5a41eda3ddfd0b3ef1e4a3e74f0d5f624b370f4807c8d0a1f03db1b7
