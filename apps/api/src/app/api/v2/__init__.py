# apps/api/src/app/api/versions.py

from fastapi import APIRouter

from app.features.agent_saul.adapters.inbound.agui.router import router as agent_saul_agui_router
from app.features.agent_saul.adapters.inbound.http.router import router as agent_saul_router
from app.features.auth.adapters.inbound.http.admin_users_router import router as users_router
from app.features.auth.adapters.inbound.http.router import router as auth_router
from app.features.auth.adapters.inbound.http.tenant_router import router as tenant_router
from app.features.billing.credits.router import admin_router as credit_admin_router
from app.features.billing.credits.router import internal_router as credit_internal_router
from app.features.billing.credits.router import operator_router as credit_operator_router
from app.features.billing.dunning.router import router as dunning_router
from app.features.billing.invoices.router import router as invoices_router
from app.features.billing.payments.router import router as payments_router
from app.features.billing.plans.router import router as plans_router
from app.features.billing.subscriptions.router import router as subscriptions_router
from app.features.billing.webhooks.router import router as webhooks_router
from app.features.crawler.adapters.inbound.http.router import router as crawler_router
from app.features.documents.adapters.inbound.http.router import router as documents_router
from app.features.health.adapters.inbound.http.router import router as health_router
from app.features.profile.adapters.inbound.http.router import router as profile_router
from app.features.search.adapters.inbound.http.router import router as search_router
from app.platform.http.envelope import StrictEnvelopeAPIRouter

billing_router = APIRouter(tags=["billing"])
for _router in (
    plans_router,
    subscriptions_router,
    payments_router,
    invoices_router,
    webhooks_router,
    dunning_router,
    credit_admin_router,
    credit_internal_router,
    credit_operator_router,
):
    billing_router.include_router(_router)

v2_router = StrictEnvelopeAPIRouter(prefix="/api/v2")
v2_router.include_router(auth_router)
v2_router.include_router(tenant_router)
v2_router.include_router(crawler_router)
v2_router.include_router(health_router)
v2_router.include_router(users_router)
v2_router.include_router(profile_router)
v2_router.include_router(documents_router)
v2_router.include_router(agent_saul_router)
v2_router.include_router(agent_saul_agui_router)
v2_router.include_router(search_router)
v2_router.include_router(billing_router)
