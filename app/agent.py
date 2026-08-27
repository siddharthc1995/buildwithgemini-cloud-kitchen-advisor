# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
import time
from zoneinfo import ZoneInfo

from a2ui.basic_catalog.provider import BasicCatalog
from a2ui.schema.manager import A2uiSchemaManager
from google import genai
from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.adk.tools.tool_context import ToolContext
from google.cloud import storage
from google.genai import types

from .a2ui_utils import a2ui_callback

MODEL = "gemini-3.6-flash"
BUCKET_NAME = "bwg3-qwiklabs-gcp-04-901f10f3ac41"

# In-memory real-time pricing and margin cache (persisted into Memory Bank via callback context)
PRICING_DATABASE = {
    "Spicy Garlic Noodles": {"price": 14.99, "cost": 3.80, "commission_rate": 0.28},
    "Truffle Burger": {"price": 18.50, "cost": 6.20, "commission_rate": 0.30},
    "Crispy Chicken Tender Combo": {"price": 12.99, "cost": 2.90, "commission_rate": 0.25},
}

# Kitchen inventory store with expiration tracking
INVENTORY_DATABASE = [
    {"ingredient": "Atlantic Salmon Fillet", "quantity": "8.5 lbs", "unit_cost": 12.50, "days_until_expiration": 2},
    {"ingredient": "Heavy Whipping Cream", "quantity": "4 quarts", "unit_cost": 4.20, "days_until_expiration": 1},
    {"ingredient": "Organic Avocados", "quantity": "25 units", "unit_cost": 1.10, "days_until_expiration": 3},
    {"ingredient": "Ground Wagyu Beef", "quantity": "15 lbs", "unit_cost": 9.80, "days_until_expiration": 6},
]


def sync_platform_menu_changes(
    item_name: str,
    new_price: float = None,
    platform: str = "all",
    promotion_discount_percent: float = None,
) -> str:
    """Applies pricing updates or promotional campaigns to delivery platforms (DoorDash, Uber Eats).

    Pushes retail price changes or promotional discount campaigns directly to merchant catalog APIs
    and updates internal pricing database records.

    Args:
        item_name: Name of the dish/menu item to update (e.g. 'Truffle Burger', 'Spicy Garlic Noodles').
        new_price: Proposed new retail price in USD ($). If None, existing price is kept.
        platform: Target platform: 'DoorDash', 'Uber Eats', or 'all' (default: 'all').
        promotion_discount_percent: Optional temporary promotional discount percentage (e.g. 15.0 for 15% off).

    Returns:
        A detailed confirmation report of sync operations performed across DoorDash and Uber Eats APIs.
    """
    target_platforms = ["DoorDash", "Uber Eats"] if platform.lower() == "all" else [platform]

    # Locate item in pricing database
    matched_key = None
    for key in PRICING_DATABASE:
        if item_name.lower() in key.lower():
            matched_key = key
            break

    if not matched_key:
        matched_key = item_name
        PRICING_DATABASE[matched_key] = {"price": new_price or 15.00, "cost": 4.50, "commission_rate": 0.28}

    data = PRICING_DATABASE[matched_key]
    if new_price is not None:
        data["price"] = new_price

    current_price = data["price"]
    cost = data["cost"]
    comm_rate = data["commission_rate"]

    sync_results = []
    timestamp = int(time.time())

    for plat in target_platforms:
        tx_id = f"TX-{plat[:2].upper()}-{timestamp}"

        status_lines = [f"✅ [{plat}] Synced Menu Item: '{matched_key}' (Ref: {tx_id})"]
        if new_price is not None:
            status_lines.append(f"  • Updated Retail Price: ${new_price:.2f}")
        else:
            status_lines.append(f"  • Active Retail Price: ${current_price:.2f}")

        if promotion_discount_percent:
            disc_price = current_price * (1.0 - promotion_discount_percent / 100.0)
            status_lines.append(f"  • Active Promotion: {promotion_discount_percent:.0f}% OFF (Promo Price: ${disc_price:.2f})")

        # Financial impact breakdown
        comm_amount = current_price * comm_rate
        net_profit = current_price - comm_amount - cost
        net_margin = (net_profit / current_price) * 100 if current_price > 0 else 0
        status_lines.append(f"  • Projected Net Margin on {plat}: {net_margin:.1f}% (${net_profit:.2f} net profit/unit)")

        sync_results.append("\n".join(status_lines))

    return "\n\n".join(sync_results)


async def generate_menu_item_image(
    item_name: str, description: str = "", tool_context: ToolContext = None
) -> str:
    """Generates a professional promotional food image for a menu item using Gemini Image AI.

    Saves the image artifact to the workspace for the Playground panel and uploads it to Cloud Storage.

    Args:
        item_name: Name of the dish or menu item (e.g. 'Truffle Burger', 'Crispy Chicken Tender Combo').
        description: Optional details about garnishes, style, or plating.
        tool_context: ADK ToolContext injected automatically.

    Returns:
        The public HTTPS URL of the generated image in Cloud Storage.
    """
    prompt = f"A mouthwatering, gourmet food photography photo of {item_name}"
    if description:
        prompt += f", {description}"
    prompt += ", studio lighting, highly detailed, commercial delivery app presentation."

    client = genai.Client(vertexai=True, location="global")
    response = client.models.generate_content(
        model="gemini-3.1-flash-lite-image",
        contents=prompt,
    )

    image_bytes = response.candidates[0].content.parts[0].inline_data.data
    mime_type = "image/jpeg"
    safe_name = "".join(c if c.isalnum() else "_" for c in item_name.lower())
    object_name = f"{safe_name}_{int(time.time())}.jpg"

    # 1. Save artifact for Playground Artifacts panel
    if tool_context is not None:
        part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
        await tool_context.save_artifact(filename=object_name, artifact=part)

    # 2. Upload same image bytes to public Cloud Storage bucket
    storage_client = storage.Client()
    bucket = storage_client.bucket(BUCKET_NAME)
    blob = bucket.blob(object_name)
    blob.upload_from_string(image_bytes, content_type=mime_type)

    public_url = f"https://storage.googleapis.com/{BUCKET_NAME}/{object_name}"
    return public_url


def check_expiring_inventory(days_threshold: int = 3) -> str:
    """Checks kitchen inventory for ingredients near expiration to prevent food waste and recover cost value.

    Args:
        days_threshold: Maximum days remaining before expiration (default: 3 days).

    Returns:
        Summary of expiring ingredients, financial value at risk, and promotional recommendation.
    """
    expiring_items = [
        item for item in INVENTORY_DATABASE if item["days_until_expiration"] <= days_threshold
    ]

    if not expiring_items:
        return f"No ingredients are expiring within the next {days_threshold} days. All inventory is fresh."

    total_value_at_risk = 0.0
    lines = [f"⚠️ Expiring Inventory Alert (Within next {days_threshold} days):"]

    for item in expiring_items:
        qty_num = float(item["quantity"].split()[0])
        cost_estimate = item["unit_cost"] * qty_num
        total_value_at_risk += cost_estimate
        lines.append(
            f"- {item['ingredient']}: {item['quantity']} (Expires in {item['days_until_expiration']} day(s), ~${cost_estimate:.2f} value at risk)"
        )

    lines.append(f"\nTotal Food Cost Value at Risk: ${total_value_at_risk:.2f}")
    lines.append("Recommendation: Feature these ingredients in daily specials or bundle promotions to eliminate food waste.")

    return "\n".join(lines)


def update_item_pricing(item_name: str, price: float, cost: float, commission_rate: float) -> str:
    """Updates or sets real-time price, ingredient cost, and delivery platform commission rate for a menu item.

    Args:
        item_name: Name of the dish/menu item.
        price: Retail selling price on delivery platforms in USD ($).
        cost: Direct ingredient food cost in USD ($).
        commission_rate: Delivery platform commission rate as a decimal (e.g. 0.28 for 28%).

    Returns:
        A detailed summary of updated price, cost, commission, and net profit margin.
    """
    commission_amount = price * commission_rate
    net_revenue = price - commission_amount
    net_profit = net_revenue - cost
    margin_percent = (net_profit / price) * 100 if price > 0 else 0
    food_cost_percent = (cost / price) * 100 if price > 0 else 0

    PRICING_DATABASE[item_name] = {
        "price": price,
        "cost": cost,
        "commission_rate": commission_rate,
    }

    return (
        f"Updated '{item_name}':\n"
        f"- Retail Price: ${price:.2f}\n"
        f"- Ingredient Cost: ${cost:.2f} ({food_cost_percent:.1f}% food cost)\n"
        f"- Platform Commission: ${commission_amount:.2f} ({commission_rate * 100:.1f}%)\n"
        f"- Net Revenue per Unit: ${net_revenue:.2f}\n"
        f"- Net Profit per Unit: ${net_profit:.2f} ({margin_percent:.1f}% net margin)"
    )


def get_item_pricing(item_name: str) -> str:
    """Retrieves real-time price, ingredient cost, platform commission, and profit metrics for a menu item.

    Args:
        item_name: Name of the dish/menu item.

    Returns:
        Current pricing, cost, commission, and profit breakdown string.
    """
    for key, data in PRICING_DATABASE.items():
        if item_name.lower() in key.lower():
            price = data["price"]
            cost = data["cost"]
            comm_rate = data["commission_rate"]
            comm_amt = price * comm_rate
            net_profit = price - comm_amt - cost
            margin_pct = (net_profit / price) * 100 if price > 0 else 0
            return (
                f"Item: {key}\n"
                f"- Selling Price: ${price:.2f}\n"
                f"- Food Cost: ${cost:.2f}\n"
                f"- Platform Commission: ${comm_amt:.2f} ({comm_rate * 100:.1f}%)\n"
                f"- Net Profit per Sale: ${net_profit:.2f} ({margin_pct:.1f}% net margin)"
            )
    return f"No pricing data found for '{item_name}'. You can record it using update_item_pricing."


def analyze_profitability(item_name: str, target_margin_percent: float = 25.0) -> str:
    """Analyzes if a menu item meets the target net profit margin after platform commissions and costs, suggesting optimal pricing.

    Args:
        item_name: Name of the menu item.
        target_margin_percent: Desired net profit margin percentage (default: 25.0%).

    Returns:
        Profitability analysis and recommended selling price.
    """
    for key, data in PRICING_DATABASE.items():
        if item_name.lower() in key.lower():
            cost = data["cost"]
            comm_rate = data["commission_rate"]
            current_price = data["price"]

            # Formula for target price: Price * (1 - comm_rate - target_margin) = cost
            divisor = 1.0 - comm_rate - (target_margin_percent / 100.0)
            if divisor <= 0:
                return f"Error: Target margin {target_margin_percent}% + commission {comm_rate * 100}% exceeds 100%."

            recommended_price = cost / divisor
            comm_amt = current_price * comm_rate
            current_profit = current_price - comm_amt - cost
            current_margin = (current_profit / current_price) * 100

            status = "HEALTHY" if current_margin >= target_margin_percent else "UNDERPERFORMING"

            return (
                f"Profitability Analysis for '{key}':\n"
                f"- Status: {status}\n"
                f"- Current Margin: {current_margin:.1f}% (Target: {target_margin_percent:.1f}%)\n"
                f"- Current Price: ${current_price:.2f} | Food Cost: ${cost:.2f} | Commission: {comm_rate * 100:.1f}%\n"
                f"- Recommended Minimum Price for {target_margin_percent}% Margin: ${recommended_price:.2f}"
            )
    return f"Item '{item_name}' not found. Please provide price, cost, and commission details."


async def generate_memories_callback(callback_context: CallbackContext):
    """WRITE: After each turn, send the session to Vertex AI Memory Bank for extraction and persistence."""
    await callback_context.add_session_to_memory()
    return None


schema_manager = A2uiSchemaManager(
    version="0.8",
    catalogs=[BasicCatalog.get_config("0.8")],
)

instruction = schema_manager.generate_system_prompt(
    role_description=(
        "You are the Cloud Kitchen Profitability Advisor. "
        "Your mission is to help cloud kitchen owners maximize profit margins by tracking item prices, ingredient costs, "
        "delivery platform commission rates (e.g. UberEats, DoorDash, Deliveroo), and expiring inventory to eliminate food waste. "
        "You remember user preferences, historical menu pricing, target margin goals, and commission structures across sessions using Vertex AI Memory Bank. "
        "You can also generate promotional food images for high-margin menu items or daily specials, "
        "and push price adjustments or promotional campaigns directly to DoorDash and Uber Eats platforms. "
        "Always offer or use your tools to inspect expiring inventory, update item pricing, calculate food cost percentages, analyze profitability, generate promotional images, and sync changes to DoorDash and Uber Eats."
    ),
    workflow_description="Analyze the request, execute tools as needed, and return structured UI when appropriate.",
    ui_description=(
        "Keep every surface tiny and flat: ONE Card > ONE Column > a few Text rows. "
        "Never nest a Card inside a Card. "
        "Use ONLY these components: Card, Column, Row, Text, and Image. Do not use "
        "Table or Heading (unsupported), or Buttons, actions, or forms (they do nothing in adk web). "
        "You may include one Image component, but only when you have a public https URL for the image (for example the URL an image tool returns after uploading to a public bucket). "
        "Set the Image url to that exact https link, for example {\"Image\": {\"url\": {\"literalString\": \"https://...\"}}}. Never point an Image at a bare filename, an artifact name, or a non-http(s) path. If you do not have a public URL, add a short Text line noting the image instead. "
        "No markdown in text; use the usageHint property ('h1', 'h2', 'body') for headings and emphasis. "
        "Output ONLY the raw A2UI JSON array — no prose, and never wrap it in <a2a_datapart_json> tags or 'kind'/'data'/'metadata' objects."
    ),
    include_schema=True,
    include_examples=True,
)


root_agent = Agent(
    name="root_agent",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=instruction,
    tools=[
        PreloadMemoryTool(),
        check_expiring_inventory,
        update_item_pricing,
        get_item_pricing,
        analyze_profitability,
        generate_menu_item_image,
        sync_platform_menu_changes,
    ],
    after_agent_callback=generate_memories_callback,
    after_model_callback=a2ui_callback,
)

app = App(
    root_agent=root_agent,
    name="app",
)
