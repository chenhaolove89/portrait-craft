import type { CullRating } from "../services/culling";

export type ReviewFlag = "none" | "keep" | "reject";

export interface ReviewSelection {
  image_id: string;
  rating: CullRating;
  flag: ReviewFlag;
  comment: string;
}

export interface ReviewSubmission {
  client_id: string;
  client_name: string;
  version: number;
  submitted_at: string;
  selections: ReviewSelection[];
}

export interface ReviewPublicImage {
  image_id: string;
  filename: string;
  photographer_rating: CullRating;
  photographer_flag: ReviewFlag;
  width: number;
  height: number;
  preview_url: string;
}

export interface ReviewPublicGallery {
  title: string;
  expires_at: string;
  images: ReviewPublicImage[];
  submission: ReviewSubmission | null;
}

export interface ReviewAdminImage {
  image_id: string;
  filename: string;
  photographer_rating: CullRating;
  photographer_flag: ReviewFlag;
  width: number;
  height: number;
}

export interface ReviewAdminGallery {
  review_id: string;
  title: string;
  status: "active" | "expired" | "revoked";
  created_at: string;
  expires_at: string;
  images: ReviewAdminImage[];
  submissions: ReviewSubmission[];
}

export interface ReviewCreated {
  review: ReviewAdminGallery;
  share_url: string;
}

export interface ReviewApplyItem {
  source_path: string;
  rating: CullRating;
  flag: ReviewFlag;
  comment: string;
}

export interface ReviewApplyResult {
  review_id: string;
  client_id: string;
  client_name: string;
  version: number;
  items: ReviewApplyItem[];
}
