# NimbusCloud Product Overview

Last updated: 1 July 2026

NimbusCloud is a cloud platform for startups and mid-sized companies. It offers three core products, available in three regions.

## Nimbus Storage

Object storage for files of any size: backups, images, video and data lakes.

- Durability: 99.999999999% ("eleven nines"). Every object is copied to three data centres in the same region.
- Maximum object size: 5 TB. Uploads larger than 100 MB should use multipart upload.
- Storage classes: **Standard** for frequently used data, and **Archive** for data accessed less than once a year. Archive is 80% cheaper, but retrieving a file takes up to 12 hours.
- Bucket names are globally unique across all customers.

## Nimbus Functions

Serverless functions that run your code in response to events, without managing servers.

- Supported languages: Python, Node.js, Go and Java.
- Maximum execution time: 15 minutes per invocation.
- Memory: from 128 MB up to 10 GB per function.
- Cold starts are typically under 300 ms for Python and Node.js.

## Nimbus Vault

A secrets manager for API keys, database passwords and certificates.

- Secrets are encrypted with AES-256 and can only be read by services you explicitly grant access.
- Automatic rotation: database passwords can be rotated automatically every 90 days, or on a custom schedule.
- Every read of a secret is recorded in an audit log, kept for 1 year.

## Regions

| Region code | Location | Launched |
| --- | --- | --- |
| in-west-1 | Mumbai, India | 2023 |
| uk-south-1 | London, United Kingdom | 2024 |
| us-central-1 | Austin, United States | 2022 |

Data never leaves the region you choose unless you set up cross-region replication yourself.

## Support plans

| Plan | Support channel | First response time |
| --- | --- | --- |
| Free | Community forum only | No guarantee |
| Pro | Email and chat | Within 24 hours |
| Enterprise | Email, chat and phone, plus a named account manager | Within 1 hour for Severity 1 incidents, 8 hours for others |
