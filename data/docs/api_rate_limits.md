# NimbusCloud API Rate Limits

Last updated: 10 September 2026 · Applies to API version v2

Rate limits protect the platform from overload and keep performance fair for all customers. Limits are applied **per account**, not per API key: creating more keys does not raise your limit.

## Limits by plan

| Plan | Requests per minute | Burst limit | Requests per day |
| --- | --- | --- | --- |
| Free | 60 | 100 | 10,000 |
| Pro | 600 | 1,000 | 1,000,000 |
| Enterprise | 6,000 (default, can be raised) | 10,000 | Unlimited |

The **burst limit** is the maximum number of requests allowed in any single 10-second window. It lets short spikes through without immediately returning errors.

Enterprise customers can request a higher limit through their account manager. Increases are usually approved within 2 business days.

## Rate limit headers

Every API response includes these headers:

- `X-RateLimit-Limit`: your per-minute limit.
- `X-RateLimit-Remaining`: how many requests you have left in the current minute.
- `X-RateLimit-Reset`: the Unix timestamp when the current window resets.

When you exceed the limit, the API returns HTTP 429 with error code NC-4029 and a `Retry-After` header giving the number of seconds to wait.

## Recommended retry strategy

1. On a 429 response, wait for the number of seconds in `Retry-After`.
2. If there is no `Retry-After` header, use exponential backoff: wait 1 second, then 2, then 4, and so on.
3. Add random jitter (a small random extra delay) so that many clients do not retry at the same moment.
4. Stop after 5 retries and report the error.

## Tips to stay under your limit

- Cache responses that do not change often, such as bucket listings.
- Use batch endpoints where available: `POST /v2/storage/batch` handles up to 100 operations in one request and counts as a single request.
- Spread scheduled jobs across the hour instead of starting them all at minute 0.
