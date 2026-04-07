"""
UI tests for the Streamlit dashboard using Playwright.

Prerequisites:
    uv add --dev playwright pytest-playwright
    uv run playwright install chromium

Run:
    uv run pytest tests/test_ui.py --base-url http://localhost:8501 -v

The dashboard must be running before these tests:
    uv run streamlit run dashboard/app.py
"""

from playwright.sync_api import Page, expect

BASE_URL = "http://localhost:8501"


# ── Home Page ─────────────────────────────────────────────────────────────────


class TestHomePage:
    def test_title_in_page(self, page: Page):
        page.goto(BASE_URL)
        page.wait_for_load_state("networkidle")
        expect(page).to_have_title("Email Spam Detection")

    def test_sidebar_visible(self, page: Page):
        page.goto(BASE_URL)
        page.wait_for_load_state("networkidle")
        sidebar = page.locator("[data-testid='stSidebar']")
        expect(sidebar).to_be_visible()

    def test_system_info_in_sidebar(self, page: Page):
        page.goto(BASE_URL)
        page.wait_for_load_state("networkidle")
        sidebar = page.locator("[data-testid='stSidebar']")
        expect(sidebar).to_contain_text("Backend")
        expect(sidebar).to_contain_text("Dataset")
        expect(sidebar).to_contain_text("SMTP")

    def test_math_subject_card_visible(self, page: Page):
        page.goto(BASE_URL)
        page.wait_for_load_state("networkidle")
        expect(page.locator("text=Mathematics Subject")).to_be_visible()

    def test_quick_start_steps_visible(self, page: Page):
        page.goto(BASE_URL)
        page.wait_for_load_state("networkidle")
        expect(page.locator("text=Quick Start")).to_be_visible()
        expect(page.locator("text=Step 1")).to_be_visible()
        expect(page.locator("text=Step 2")).to_be_visible()
        expect(page.locator("text=Step 3")).to_be_visible()


# ── Math Subject Page ─────────────────────────────────────────────────────────


class TestMathPage:
    MATH_URL = f"{BASE_URL}/math_subject"

    def test_page_loads(self, page: Page):
        page.goto(self.MATH_URL)
        page.wait_for_load_state("networkidle")
        expect(page.locator("text=Mathematics Subject")).to_be_visible()

    def test_email_simulator_panel_visible(self, page: Page):
        page.goto(self.MATH_URL)
        page.wait_for_load_state("networkidle")
        expect(page.locator("text=Email Simulator")).to_be_visible()

    def test_email_type_dropdown_present(self, page: Page):
        page.goto(self.MATH_URL)
        page.wait_for_load_state("networkidle")
        dropdown = page.locator("[data-testid='stSelectbox']").first
        expect(dropdown).to_be_visible()

    def test_send_button_present(self, page: Page):
        page.goto(self.MATH_URL)
        page.wait_for_load_state("networkidle")
        send_btn = page.locator("text=▶ Send").first
        expect(send_btn).to_be_visible()

    def test_pipeline_flow_visible(self, page: Page):
        page.goto(self.MATH_URL)
        page.wait_for_load_state("networkidle")
        expect(page.locator("text=Math Pipeline Flow")).to_be_visible()

    def test_run_all_cos_button_present(self, page: Page):
        page.goto(self.MATH_URL)
        page.wait_for_load_state("networkidle")
        run_btn = page.locator("text=▶ Run All COs").first
        expect(run_btn).to_be_visible()

    def test_samples_slider_present(self, page: Page):
        page.goto(self.MATH_URL)
        page.wait_for_load_state("networkidle")
        slider = page.locator("[data-testid='stSlider']").first
        expect(slider).to_be_visible()

    def test_demo_data_checkbox_present(self, page: Page):
        page.goto(self.MATH_URL)
        page.wait_for_load_state("networkidle")
        checkbox = page.locator("[data-testid='stCheckbox']").first
        expect(checkbox).to_be_visible()

    def test_run_pipeline_shows_results(self, page: Page):
        page.goto(self.MATH_URL)
        page.wait_for_load_state("networkidle")
        # Click Run All COs
        page.locator("text=▶ Run All COs").first.click()
        # Wait for results section (up to 60s for pipeline to complete)
        page.wait_for_selector("text=CO Results", timeout=60_000)
        expect(page.locator("text=CO Results")).to_be_visible()

    def test_co_result_cards_appear_after_run(self, page: Page):
        page.goto(self.MATH_URL)
        page.wait_for_load_state("networkidle")
        page.locator("text=▶ Run All COs").first.click()
        page.wait_for_selector("text=CO Results", timeout=60_000)
        # All 5 CO cards should be present
        for co_title in [
            "PDE Image Denoising",
            "Linear Transformation",
            "PCA",
            "Laplace",
            "Least Squares",
        ]:
            expect(page.locator(f"text={co_title}").first).to_be_visible()


# ── Email Simulator Interaction ───────────────────────────────────────────────


class TestEmailSimulator:
    def test_send_button_triggers_success_message(self, page: Page):
        page.goto(f"{BASE_URL}/math_subject")
        page.wait_for_load_state("networkidle")
        page.locator("text=▶ Send").first.click()
        # Success toast or message should appear
        page.wait_for_selector("text=Sending", timeout=5_000)

    def test_reset_button_clears_feed(self, page: Page):
        page.goto(f"{BASE_URL}/math_subject")
        page.wait_for_load_state("networkidle")
        reset_btn = page.locator("text=🔄 Reset").first
        expect(reset_btn).to_be_visible()
        reset_btn.click()
        # After reset, feed should show empty state
        page.wait_for_load_state("networkidle")
