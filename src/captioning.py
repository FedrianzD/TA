from util import resolve_image_path
from cache_manager import ImageCacheManager
import pandas as pd
import asyncio

cache_manager = ImageCacheManager(claim_cache_file="data/claim_cache.json", evidence_cache_file="data/evidence_cache.json")

async def main():
    df_dev = pd.read_csv('data/dev_set.csv')
    df_test = pd.read_csv('data/test_set.csv')
    df_combined = pd.concat([df_dev, df_test], ignore_index=True)

    for row in df_combined.itertuples():
        claim_image_path = resolve_image_path(getattr(row, "picture1_path", None), "picture-1")
        evidence_image_path = resolve_image_path(getattr(row, "picture2_path", None), "picture-2")

        claim_task = cache_manager.get_cached_claim_caption_async(claim_image_path)
        evidence_task = cache_manager.get_cached_evidence_caption_async(evidence_image_path)
        claim_caption, evidence_caption = await asyncio.gather(claim_task, evidence_task)

        # print(f"Claim Caption: {claim_caption}")
        # print(f"Evidence Caption: {evidence_caption}")


if __name__ == "__main__":
    asyncio.run(main())