
import pandas as pd
import numpy as np
from olist.utils import haversine_distance
from olist.data import Olist


class Order:
    '''
    DataFrames containing all orders as index,
    and various properties of these orders as columns
    '''

    def __init__(self):
        self.data = Olist().get_data()

    def get_wait_time(self, is_delivered=True):
        """
        Returns a DataFrame with:
        order_id, wait_time, expected_wait_time,
        delay_vs_expected, order_status
        """
        orders = self.data["orders"].copy()

        if is_delivered:
            orders = orders[
                orders["order_status"] == "delivered"
            ].copy()

        date_columns = [
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date"
        ]

        for col in date_columns:
            orders[col] = pd.to_datetime(
                orders[col], errors="coerce"
            )

        orders["wait_time"] = (
            orders["order_delivered_customer_date"]
            - orders["order_purchase_timestamp"]
        ).dt.total_seconds() / 86400

        orders["expected_wait_time"] = (
            orders["order_estimated_delivery_date"]
            - orders["order_purchase_timestamp"]
        ).dt.total_seconds() / 86400

        orders["delay_vs_expected"] = (
            orders["order_delivered_customer_date"]
            - orders["order_estimated_delivery_date"]
        ).dt.total_seconds().div(86400).clip(lower=0)

        return orders[
            [
                "order_id",
                "wait_time",
                "expected_wait_time",
                "delay_vs_expected",
                "order_status"
            ]
        ]

    def get_review_score(self):
        """
        Returns a DataFrame with:
        order_id, dim_is_five_star,
        dim_is_one_star, review_score
        """
        reviews = self.data["order_reviews"].copy()

        reviews["dim_is_five_star"] = (
            reviews["review_score"] == 5
        ).astype(int)

        reviews["dim_is_one_star"] = (
            reviews["review_score"] == 1
        ).astype(int)

        return reviews[
            [
                "order_id",
                "dim_is_five_star",
                "dim_is_one_star",
                "review_score"
            ]
        ]

    def get_number_items(self):
        """
        Returns a DataFrame with:
        order_id, number_of_items
        """
        items = self.data["order_items"].copy()

        return (
            items.groupby("order_id")
            .size()
            .reset_index(name="number_of_items")
        )

    def get_number_sellers(self):
        """
        Returns a DataFrame with:
        order_id, number_of_sellers
        """
        items = self.data["order_items"].copy()

        return (
            items.groupby("order_id")["seller_id"]
            .nunique()
            .reset_index(name="number_of_sellers")
        )

    def get_price_and_freight(self):
        """
        Returns a DataFrame with:
        order_id, price, freight_value
        """
        items = self.data["order_items"].copy()

        return (
            items.groupby("order_id")[
                ["price", "freight_value"]
            ]
            .sum()
            .reset_index()
        )

    # Optional
    def get_distance_seller_customer(self):
        """
        Returns a DataFrame with:
        order_id, distance_seller_customer
        """
        pass  # YOUR CODE HERE

    def get_training_data(
        self,
        is_delivered=True,
        with_distance_seller_customer=False
    ):
        """
        Returns a clean DataFrame without NaN,
        combining all order features.
        """

        training_data = self.get_wait_time(
            is_delivered=is_delivered
        )

        training_data = training_data.merge(
            self.get_review_score(),
            on="order_id",
            how="left"
        )

        training_data = training_data.merge(
            self.get_number_items(),
            on="order_id",
            how="left"
        )

        training_data = training_data.merge(
            self.get_number_sellers(),
            on="order_id",
            how="left"
        )

        training_data = training_data.merge(
            self.get_price_and_freight(),
            on="order_id",
            how="left"
        )

        if with_distance_seller_customer:
            raise NotImplementedError(
                "Optional distance calculation is not implemented."
            )

        return training_data.dropna()
