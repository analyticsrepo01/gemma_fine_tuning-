# Design Document: Order Processing API v3
Author: Platform Team | Date: 2025-02-10 | Status: Approved

## Overview
The Order Processing API handles all customer orders from placement through fulfillment.
It processes ~50,000 orders/day with peaks of 200,000 during flash sales.

## Architecture
The system uses an event-driven microservices architecture:
- **Order API** (Go): Accepts orders, validates input, publishes to Pub/Sub
- **Validation Service** (Python): Checks inventory, pricing, fraud rules
- **Payment Service** (Java): Processes payments via Stripe/PayPal
- **Fulfillment Service** (Go): Manages warehouse picking and shipping

Each service has its own PostgreSQL database (no shared databases).
Inter-service communication uses Google Cloud Pub/Sub for async messaging.

## Retry Policy
- Payment failures: retry 3x with exponential backoff (1s, 2s, 4s)
- Fulfillment failures: retry 5x over 24 hours, then alert ops team
- Validation failures: no retry (return error to customer immediately)

## SLAs
- Order placement to confirmation: < 2 seconds (P99)
- Order to shipment: < 24 hours (business days)
- System availability: 99.95%

## Known Limitations
- Max 10 items per order (cart size limit)
- International orders > $500 require manual compliance review
- Refunds take 5-7 business days due to bank processing

## Error Handling
All errors use RFC 7807 Problem Details format:
```json
{"type": "/errors/insufficient-inventory",
 "title": "Insufficient Inventory",
 "status": 409,
 "detail": "Only 3 units of SKU-12345 available, 5 requested",
 "instance": "/orders/ORD-98765"}
```
