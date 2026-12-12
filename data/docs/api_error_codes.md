# NimbusCloud API Error Codes

Last updated: 10 September 2026 · Applies to API version v2

Every failed API call returns an HTTP status code and a NimbusCloud error code in the response body, for example:

```json
{"error": {"code": "NC-4031", "message": "Access token expired", "request_id": "req_8f2a91"}}
```

Always include the `request_id` when contacting support. It lets the support team find your exact request in our logs.

## 1xxx: Request errors

### NC-1001: Invalid request body
**HTTP status:** 400
**Cause:** The request body is not valid JSON, or a field has the wrong type (for example a string where a number is expected).
**Fix:** Validate your JSON before sending it and check field types against the API reference.

### NC-1002: Missing required field
**HTTP status:** 400
**Cause:** A field marked as required in the API reference was not included.
**Fix:** The `message` field names the missing field. Add it and retry.

## 2xxx: Authentication and permission errors

### NC-2001: Authentication failed
**HTTP status:** 401
**Cause:** The API key is missing, mistyped, or has been deleted.
**Fix:** Check the `Authorization: Bearer <key>` header. Create a new key in the Console under Settings > API Keys if needed.

### NC-2003: Insufficient permissions
**HTTP status:** 403
**Cause:** The key is valid but does not have the scope required for this action, for example calling `storage.delete` with a read-only key.
**Fix:** Create a key with the required scope. Scopes cannot be added to an existing key.

## 3xxx: Resource errors

### NC-3001: Resource not found
**HTTP status:** 404
**Cause:** The bucket, function or secret does not exist, or exists in a different region.
**Fix:** Check the resource name and make sure you are calling the correct regional endpoint.

### NC-3002: Bucket already exists
**HTTP status:** 409
**Cause:** Bucket names are globally unique across all NimbusCloud customers.
**Fix:** Choose a different name. We recommend prefixing bucket names with your company name.

## 4xxx: Rate limit and token errors

### NC-4029: Rate limit exceeded
**HTTP status:** 429
**Cause:** Your account sent more requests than your plan allows. See the Rate Limits document for limits per plan.
**Fix:** Wait for the number of seconds in the `Retry-After` response header, then retry with exponential backoff.

### NC-4031: Access token expired
**HTTP status:** 401
**Cause:** OAuth access tokens expire 60 minutes after they are issued.
**Fix:** Call `POST /v2/auth/refresh` with your refresh token to get a new access token. Refresh tokens are valid for 30 days. Do not ask users to log in again.

### NC-4032: Access token revoked
**HTTP status:** 401
**Cause:** The token was revoked by an administrator, or the user changed their password.
**Fix:** Refreshing will not work. The user must log in again to get a new token.

## 5xxx: Server errors

### NC-5000: Internal server error
**HTTP status:** 500
**Cause:** An unexpected error on our side.
**Fix:** Retry with exponential backoff. If it keeps happening, contact support with the `request_id`.

### NC-5003: Service temporarily unavailable
**HTTP status:** 503
**Cause:** Planned maintenance or a temporary overload. Planned maintenance is announced at least 72 hours in advance on status.nimbuscloud.example.
**Fix:** Retry with exponential backoff. Check the status page for ongoing incidents.
