"""
P17-T9: Auto Form Fill

Automatic form detection, filling with credentials/addresses/files,
submission handling, and download management.
"""

import asyncio
import os
import random
import string
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union, Callable, Awaitable
from playwright.async_api import Page, ElementHandle, FileChooser, Download
from playwright.async_api import TimeoutError as PlaywrightTimeoutError


@dataclass
class FormField:
    """Represents a form field."""
    selector: str
    field_type: str  # text, email, password, select, checkbox, radio, file, textarea, etc.
    name: str
    label: str = ""
    placeholder: str = ""
    required: bool = False
    value: str = ""
    options: List[str] = field(default_factory=list)  # For select/radio
    autocomplete: str = ""


@dataclass
class FormData:
    """Data to fill a form."""
    fields: Dict[str, Any] = field(default_factory=dict)
    # Special keys
    submit_selector: Optional[str] = None
    wait_after_submit: float = 2.0
    handle_download: bool = False
    download_path: Optional[str] = None


@dataclass
class FormFillResult:
    """Result of form filling."""
    success: bool
    filled_fields: List[str] = field(default_factory=list)
    failed_fields: List[str] = field(default_factory=list)
    submit_result: Optional[Any] = None
    download_path: Optional[str] = None
    error: Optional[str] = None


class AutoFormFill:
    """
    Automatic form detection and filling.

    Features:
    - Form detection and field analysis
    - Credential/address/profile management
    - Smart field matching (label, name, placeholder, autocomplete)
    - File upload handling
    - Form submission with download handling
    - CAPTCHA detection
    """

    def __init__(self):
        self.profiles: Dict[str, Dict[str, Any]] = {}
        self.field_matchers: List[Callable] = [
            self._match_by_autocomplete,
            self._match_by_name,
            self._match_by_label,
            self._match_by_placeholder,
            self._match_by_id,
        ]

    def add_profile(self, name: str, data: Dict[str, Any]):
        """Add a fill profile (credentials, address, etc.)."""
        self.profiles[name] = data

    def get_profile(self, name: str) -> Optional[Dict[str, Any]]:
        """Get a profile by name."""
        return self.profiles.get(name)

    # ==================== Form Detection ====================

    async def detect_forms(self, page: Page) -> List[Dict[str, Any]]:
        """Detect all forms on page."""
        return await page.evaluate("""() => {
            const forms = [];
            document.querySelectorAll('form').forEach((form, index) => {
                const fields = [];
                form.querySelectorAll('input, select, textarea, button').forEach((field, fieldIndex) => {
                    if (field.type === 'hidden' || field.type === 'submit' || field.type === 'button') return;

                    fields.push({
                        index: fieldIndex,
                        tag: field.tagName.toLowerCase(),
                        type: field.type || '',
                        name: field.name || '',
                        id: field.id || '',
                        class: field.className || '',
                        placeholder: field.placeholder || '',
                        required: field.required,
                        autocomplete: field.autocomplete || '',
                        value: field.value || '',
                        options: Array.from(field.options || []).map(o => o.value),
                        label: '',
                    });
                });

                // Find labels
                fields.forEach(field => {
                    if (field.id) {
                        const label = form.querySelector(`label[for="${field.id}"]`);
                        if (label) field.label = label.innerText.trim();
                    }
                    if (!field.label) {
                        const parentLabel = field.closest('label');
                        if (parentLabel) field.label = parentLabel.innerText.trim();
                    }
                });

                forms.push({
                    index: index,
                    action: form.action || '',
                    method: form.method || 'GET',
                    enctype: form.enctype || '',
                    id: form.id || '',
                    class: form.className || '',
                    fields: fields,
                });
            });
            return forms;
        }""")

    async def detect_form_fields(self, page: Page, form_selector: str = "form") -> List[FormField]:
        """Detect fields in a specific form."""
        forms = await self.detect_forms(page)
        if not forms:
            return []

        form = forms[0]  # Use first form or match by selector
        fields = []

        for f in form["fields"]:
            field_type = self._normalize_field_type(f["tag"], f["type"])
            fields.append(FormField(
                selector=f"#{f['id']}" if f['id'] else f"[name='{f['name']}']" if f['name'] else f":nth-child({f['index'] + 1})",
                field_type=field_type,
                name=f["name"],
                label=f["label"],
                placeholder=f["placeholder"],
                required=f["required"],
                value=f["value"],
                options=f["options"],
                autocomplete=f["autocomplete"],
            ))

        return fields

    def _normalize_field_type(self, tag: str, type_: str) -> str:
        """Normalize field type."""
        type_ = type_.lower()
        if tag == "select":
            return "select"
        elif tag == "textarea":
            return "textarea"
        elif tag == "input":
            if type_ in ("checkbox", "radio"):
                return type_
            elif type_ in ("file",):
                return "file"
            elif type_ in ("submit", "button", "image", "reset"):
                return "button"
            else:
                return "text"
        return "text"

    # ==================== Field Matching ====================

    def _match_by_autocomplete(self, field: FormField, data: Dict) -> Optional[Any]:
        """Match by autocomplete attribute."""
        if field.autocomplete and field.autocomplete in data:
            return data[field.autocomplete]
        return None

    def _match_by_name(self, field: FormField, data: Dict) -> Optional[Any]:
        """Match by field name."""
        if field.name and field.name in data:
            return data[field.name]
        # Try common variations
        variations = [
            field.name.replace("_", "-"),
            field.name.replace("-", "_"),
            field.name.lower(),
            field.name.upper(),
        ]
        for v in variations:
            if v in data:
                return data[v]
        return None

    def _match_by_label(self, field: FormField, data: Dict) -> Optional[Any]:
        """Match by label text."""
        if not field.label:
            return None

        label_lower = field.label.lower()
        # Common label mappings
        mappings = {
            "email": ["email", "e-mail", "email address"],
            "password": ["password", "passwd", "pass"],
            "username": ["username", "user name", "login", "user"],
            "first_name": ["first name", "firstname", "given name"],
            "last_name": ["last name", "lastname", "surname", "family name"],
            "full_name": ["full name", "name", "your name"],
            "phone": ["phone", "telephone", "mobile", "cell"],
            "address": ["address", "street address", "street"],
            "city": ["city", "town"],
            "state": ["state", "province", "region"],
            "zip": ["zip", "zip code", "postal code", "postcode"],
            "country": ["country", "nation"],
            "company": ["company", "organization", "organisation"],
            "website": ["website", "url", "web site"],
        }

        for key, labels in mappings.items():
            if any(l in label_lower for l in labels) and key in data:
                return data[key]

        # Direct label match
        if field.label in data:
            return data[field.label]

        return None

    def _match_by_placeholder(self, field: FormField, data: Dict) -> Optional[Any]:
        """Match by placeholder."""
        if not field.placeholder:
            return None

        # Same mappings as label
        placeholder_lower = field.placeholder.lower()
        mappings = {
            "email": ["email", "e-mail"],
            "password": ["password", "pass"],
            "username": ["username", "user", "login"],
            "first_name": ["first name", "first"],
            "last_name": ["last name", "last"],
            "phone": ["phone", "telephone", "mobile"],
            "address": ["address", "street"],
            "city": ["city"],
            "zip": ["zip", "postal"],
        }

        for key, words in mappings.items():
            if any(w in placeholder_lower for w in words) and key in data:
                return data[key]

        return None

    def _match_by_id(self, field: FormField, data: Dict) -> Optional[Any]:
        """Match by field ID."""
        # Extract meaningful part from ID
        if not field.selector:
            return None

        # This is a fallback - would need the actual element ID
        return None

    def _match_field(self, field: FormField, data: Dict) -> Optional[Any]:
        """Try all matchers to find value for field."""
        for matcher in self.field_matchers:
            value = matcher(field, data)
            if value is not None:
                return value
        return None

    # ==================== Form Filling ====================

    async def fill_form(
        self,
        page: Page,
        data: Union[Dict, str],
        form_selector: str = "form",
        submit: bool = False,
        submit_selector: Optional[str] = None,
        wait_after_submit: float = 2.0,
    ) -> FormFillResult:
        """
        Fill and optionally submit a form.

        Args:
            page: Playwright page
            data: Data dict or profile name
            form_selector: Form selector
            submit: Whether to submit after filling
            submit_selector: Custom submit button selector
            wait_after_submit: Wait time after submit

        Returns:
            FormFillResult
        """
        # Resolve profile
        if isinstance(data, str):
            profile_data = self.get_profile(data)
            if not profile_data:
                return FormFillResult(success=False, error=f"Profile '{data}' not found")
            data = profile_data

        # Detect form fields
        fields = await self.detect_form_fields(page, form_selector)
        if not fields:
            return FormFillResult(success=False, error="No form fields found")

        filled = []
        failed = []

        for field in fields:
            try:
                value = self._match_field(field, data)
                if value is None:
                    # Generate sensible defaults for common fields
                    value = self._generate_default(field)
                    if value is None:
                        failed.append(field.name or field.selector)
                        continue

                await self._fill_field(page, field, value)
                filled.append(field.name or field.selector)
            except Exception as e:
                failed.append(field.name or field.selector)

        result = FormFillResult(
            success=len(failed) == 0,
            filled_fields=filled,
            failed_fields=failed,
        )

        # Submit if requested
        if submit:
            submit_result = await self.submit_form(
                page, form_selector, submit_selector, wait_after_submit
            )
            result.submit_result = submit_result

        return result

    async def _fill_field(self, page: Page, field: FormField, value: Any):
        """Fill a single field based on its type."""
        element = await page.wait_for_selector(field.selector, timeout=5000)

        if field.field_type == "select":
            await element.select_option(value=str(value))
        elif field.field_type == "checkbox":
            checked = await element.is_checked()
            should_check = bool(value)
            if checked != should_check:
                await element.click()
        elif field.field_type == "radio":
            # For radio, value is the option to select
            await element.click()
        elif field.field_type == "file":
            await self._handle_file_upload(page, element, value)
        elif field.field_type == "textarea":
            await element.fill(str(value))
        else:
            # text, email, password, etc.
            await element.fill(str(value))

    async def _handle_file_upload(self, page: Page, element: ElementHandle, files: Union[str, List[str]]):
        """Handle file upload."""
        file_paths = [files] if isinstance(files, str) else files

        # Wait for file chooser
        async with page.expect_file_chooser() as fc_info:
            await element.click()
        file_chooser = await fc_info.value
        await file_chooser.set_files(file_paths)

    def _generate_default(self, field: FormField) -> Optional[str]:
        """Generate default value for field."""
        if field.field_type == "email":
            return "test@example.com"
        elif field.field_type == "password":
            return "TestPass123!"
        elif field.field_type == "text" and "name" in (field.name or "").lower():
            return "Test User"
        elif field.field_type == "tel":
            return "+1-555-0123"
        elif field.field_type == "url":
            return "https://example.com"
        elif field.field_type == "number":
            return "123"
        elif field.field_type == "date":
            return "2024-01-01"
        return None

    # ==================== Form Submission ====================

    async def submit_form(
        self,
        page: Page,
        form_selector: str = "form",
        submit_selector: Optional[str] = None,
        wait_after_submit: float = 2.0,
        wait_for_navigation: bool = True,
        handle_download: bool = False,
        download_path: Optional[str] = None,
    ) -> Any:
        """
        Submit a form and handle response.

        Args:
            page: Playwright page
            form_selector: Form selector
            submit_selector: Submit button selector
            wait_after_submit: Wait time after submit
            wait_for_navigation: Whether to wait for navigation
            handle_download: Whether to handle download
            download_path: Path to save download

        Returns:
            Submit result (navigation URL, download path, etc.)
        """
        # Find submit button
        if submit_selector:
            submit_btn = await page.wait_for_selector(submit_selector)
        else:
            # Try common submit selectors
            selectors = [
                'button[type="submit"]',
                'input[type="submit"]',
                'button:has-text("Submit")',
                'button:has-text("Sign in")',
                'button:has-text("Log in")',
                'button:has-text("Register")',
                'button:has-text("Create")',
                'button:has-text("Save")',
                'button:has-text("Continue")',
                '[role="button"]:has-text("Submit")',
            ]
            submit_btn = None
            for sel in selectors:
                submit_btn = await page.query_selector(sel)
                if submit_btn:
                    break

        if not submit_btn:
            raise ValueError("No submit button found")

        # Handle potential download
        if handle_download:
            async with page.expect_download() as download_info:
                await submit_btn.click()
            download = await download_info.value
            save_path = download_path or os.path.join(os.getcwd(), download.suggested_filename)
            await download.save_as(save_path)
            return save_path

        # Regular submit
        if wait_for_navigation:
            async with page.expect_navigation(wait_until="networkidle"):
                await submit_btn.click()
        else:
            await submit_btn.click()
            await asyncio.sleep(wait_after_submit)

        return page.url

    async def submit_and_wait(
        self,
        page: Page,
        form_selector: str = "form",
        submit_selector: Optional[str] = None,
        wait_for_selector: Optional[str] = None,
        wait_for_url: Optional[str] = None,
        timeout: float = 30.0,
    ) -> Dict[str, Any]:
        """
        Submit form and wait for specific condition.

        Args:
            page: Playwright page
            form_selector: Form selector
            submit_selector: Submit button selector
            wait_for_selector: Wait for this selector to appear
            wait_for_url: Wait for URL to match this pattern
            timeout: Timeout in seconds

        Returns:
            Dict with result info
        """
        submit_btn = await self._find_submit_button(page, form_selector, submit_selector)
        if not submit_btn:
            return {"success": False, "error": "No submit button found"}

        # Set up wait conditions
        wait_tasks = []
        if wait_for_selector:
            wait_tasks.append(page.wait_for_selector(wait_for_selector, timeout=timeout * 1000))
        if wait_for_url:
            wait_tasks.append(page.wait_for_url(wait_for_url, timeout=timeout * 1000))

        # Click and wait
        await submit_btn.click()

        if wait_tasks:
            try:
                await asyncio.gather(*wait_tasks)
            except PlaywrightTimeoutError:
                return {"success": False, "error": "Timeout waiting for condition"}

        return {
            "success": True,
            "url": page.url,
            "title": await page.title(),
        }

    async def _find_submit_button(
        self,
        page: Page,
        form_selector: str,
        submit_selector: Optional[str],
    ) -> Optional[ElementHandle]:
        """Find submit button."""
        if submit_selector:
            return await page.query_selector(submit_selector)

        # Search within form
        form = await page.query_selector(form_selector)
        if form:
            btn = await form.query_selector('button[type="submit"], input[type="submit"]')
            if btn:
                return btn

        # Global search
        selectors = [
            'button[type="submit"]',
            'input[type="submit"]',
            'button:has-text("Submit")',
            'button:has-text("Sign in")',
            'button:has-text("Log in")',
            'button:has-text("Register")',
            'button:has-text("Create")',
            'button:has-text("Save")',
        ]
        for sel in selectors:
            btn = await page.query_selector(sel)
            if btn:
                return btn

        return None

    # ==================== File Download ====================

    async def download_file(
        self,
        page: Page,
        trigger_selector: str,
        save_path: Optional[str] = None,
        timeout: float = 30.0,
    ) -> str:
        """
        Trigger and save a file download.

        Args:
            page: Playwright page
            trigger_selector: Element that triggers download
            save_path: Where to save (default: suggested filename in cwd)
            timeout: Timeout

        Returns:
            Path to saved file
        """
        async with page.expect_download(timeout=timeout * 1000) as download_info:
            await page.click(trigger_selector)
        download = await download_info.value

        path = save_path or os.path.join(os.getcwd(), download.suggested_filename)
        await download.save_as(path)
        return path

    # ==================== CAPTCHA Detection ====================

    async def detect_captcha(self, page: Page) -> Dict[str, Any]:
        """Detect common CAPTCHA types on page."""
        captchas = await page.evaluate("""() => {
            const detected = [];

            // reCAPTCHA v2
            if (document.querySelector('.g-recaptcha') || window.grecaptcha) {
                detected.push({ type: 'recaptcha_v2', selector: '.g-recaptcha' });
            }

            // reCAPTCHA v3
            if (window.grecaptcha && window.grecaptcha.execute) {
                detected.push({ type: 'recaptcha_v3' });
            }

            // hCaptcha
            if (document.querySelector('.h-captcha') || window.hcaptcha) {
                detected.push({ type: 'hcaptcha', selector: '.h-captcha' });
            }

            // Cloudflare Turnstile
            if (document.querySelector('.cf-turnstile') || window.turnstile) {
                detected.push({ type: 'turnstile', selector: '.cf-turnstile' });
            }

            // Generic image CAPTCHA
            const captchaImages = document.querySelectorAll('img[src*="captcha"], img[alt*="captcha"], img[id*="captcha"]');
            captchaImages.forEach(img => {
                detected.push({ type: 'image_captcha', selector: `img[src="${img.src}"]` });
            });

            return detected;
        }""")

        return {"detected": captchas, "count": len(captchas)}

    # ==================== Common Profiles ====================

    @staticmethod
    def create_login_profile(
        username: str,
        password: str,
        email: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a login profile."""
        return {
            "username": username,
            "password": password,
            "email": email or username,
            "login": username,
            "user": username,
            "pass": password,
            "passwd": password,
        }

    @staticmethod
    def create_address_profile(
        first_name: str,
        last_name: str,
        email: str,
        phone: str,
        address: str,
        city: str,
        state: str,
        zip_code: str,
        country: str = "US",
        company: str = "",
    ) -> Dict[str, Any]:
        """Create an address profile."""
        return {
            "first_name": first_name,
            "last_name": last_name,
            "full_name": f"{first_name} {last_name}",
            "email": email,
            "phone": phone,
            "address": address,
            "city": city,
            "state": state,
            "zip": zip_code,
            "postal_code": zip_code,
            "country": country,
            "company": company,
        }

    @staticmethod
    def create_card_profile(
        name: str,
        number: str,
        expiry: str,
        cvv: str,
        zip_code: str = "",
    ) -> Dict[str, Any]:
        """Create a credit card profile (use with caution!)."""
        return {
            "cardholder_name": name,
            "card_number": number,
            "expiry": expiry,
            "cvv": cvv,
            "billing_zip": zip_code,
        }


# ==================== High-level API ====================

async def fill_login_form(
    page: Page,
    username: str,
    password: str,
    form_selector: str = "form",
    submit: bool = True,
) -> FormFillResult:
    """Convenience function to fill login form."""
    filler = AutoFormFill()
    return await filler.fill_form(
        page,
        AutoFormFill.create_login_profile(username, password),
        form_selector=form_selector,
        submit=submit,
    )


async def fill_registration_form(
    page: Page,
    profile: Dict,
    form_selector: str = "form",
    submit: bool = True,
) -> FormFillResult:
    """Convenience function to fill registration form."""
    filler = AutoFormFill()
    return await filler.fill_form(page, profile, form_selector=form_selector, submit=submit)