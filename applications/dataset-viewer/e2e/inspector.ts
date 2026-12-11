/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { expect, type Page } from "@playwright/test";

export async function editInspector(page: Page) {
  const inspector = page.getByRole("complementary", { name: "Inspector", exact: true });
  await expect(inspector.getByRole("button", { name: /^(Edit|Read view)$/ })).toBeVisible();
  const edit = inspector.getByRole("button", { name: "Edit", exact: true });
  if (await edit.isVisible()) await edit.click();
}
